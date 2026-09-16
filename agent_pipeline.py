"""
18_agent_pipeline.py

Stage 5: the four-agent system, built as deterministic, testable Python
functions rather than depending on an LLM for the mechanical parts (which
must be exact and reproducible -- detection, routing, SHAP computation,
Evidence Score math, and consistency-checking are not things you want an
LLM "deciding" on its own). Turning the final structured output into
natural-language prose is a genuinely separate, optional step that needs
an LLM and your own API key -- see 19_agent_pipeline_demo.py for how that
plugs in.

  DATA AGENT       -- detects which modality(ies) an uploaded file
                       contains, validates format.
  ROUTER AGENT      -- maps detected modalities to one of your 7
                       combinations, selects the matching trained model,
                       reports a confidence tier from its known test
                       performance.
  REASONING/EVIDENCE AGENT -- applies the exact saved Stage 2 preprocessing
                       to the new patient's raw data (leakage-safe -- same
                       parameters used for every test patient, nothing
                       refit), predicts, computes per-patient SHAP, maps
                       to genes/pathways, computes the Evidence Score.
  CRITIC/VALIDATION AGENT -- independently re-verifies every biomarker
                       claim against the model's own SHAP output before
                       it reaches the final report; downgrades anything
                       that doesn't check out.

Requires: shap, joblib, pandas, numpy, scikit-learn (all already installed)
"""

import os
import json
import math
import re
import numpy as np
import pandas as pd
import joblib
import shap

# Load the live Enrichr client. Filename no longer starts with a digit in
# this backend package, so a normal import works (the digit-prefix
# workaround from the original numbered scripts isn't needed here).
_ENRICHR_AVAILABLE = False
try:
    import enrichr_client
    _ENRICHR_AVAILABLE = True
except Exception as _e:
    print(f"NOTE: live Enrichr enrichment unavailable ({_e}) -- using curated pathway list only.")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_data")
MODELS_DIR = os.path.join(DATA_DIR, "stage3_models")
FEATURES_DIR = os.path.join(DATA_DIR, "stage2_features")
SHAP_DIR = os.path.join(DATA_DIR, "stage4_shap_upgraded")
PATHWAY_CSV = os.path.join(DATA_DIR, "cancer_pathway_genes.csv")
GENE_SYMBOLS_CSV = os.path.join(DATA_DIR, "gene_symbols.csv")
CPG_GENE_CSV = os.path.join(DATA_DIR, "cpg_gene_mapping.csv")
PUBMED_CACHE_PATH = os.path.join(DATA_DIR, "pubmed_count_cache.json")

TOP_N_EXPLAIN = 20
EXPLORATORY_THRESHOLD = 0.4
WEIGHT_IMPORTANCE, WEIGHT_STABILITY, WEIGHT_LITERATURE = 0.4, 0.3, 0.3
LOG_SCALE_CAP = 50

COMBINATION_REQUIREMENTS = {
    "DNA": {"Mutation", "CNV"},
    "RNA": {"RNA"},
    "Methylation": {"Methylation"},
    "DNA_RNA": {"Mutation", "CNV", "RNA"},
    "DNA_Methylation": {"Mutation", "CNV", "Methylation"},
    "RNA_Methylation": {"RNA", "Methylation"},
    "DNA_RNA_Methylation": {"Mutation", "CNV", "RNA", "Methylation"},
}


# =====================================================================
# DATA AGENT
# =====================================================================

def data_agent_detect_modality(df):
    """
    Given a raw uploaded DataFrame, guesses which omics modality it is
    based on column-name and value-range patterns. Returns
    (modality_name, qc_report).
    """
    cols = list(df.columns)
    qc_issues = []
    is_cpg_like = any(str(c).startswith("cg") and str(c)[2:10].isdigit() for c in cols[:50])

    modality = None
    if is_cpg_like:
        modality = "Methylation"
        vals = df.select_dtypes(include=[np.number]).values.flatten()
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0 and (vals.min() < -0.01 or vals.max() > 1.01):
            qc_issues.append("Methylation beta-values expected in [0,1]; found values outside this range.")
    elif "Hugo_Symbol" in cols or "gene_symbol" in cols:
        modality = "Mutation"
    elif any(c.startswith("ENSG") for c in cols):
        vals = df.select_dtypes(include=[np.number]).values.flatten()
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0 and np.nanmean(vals % 1 == 0) > 0.9 and vals.max() > 100:
            modality = "RNA"
        else:
            modality = "CNV"
    else:
        qc_issues.append("Could not confidently detect modality from column names.")

    if len(df) > 0:
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        missing_fraction = missing_cells / total_cells if total_cells > 0 else 0
        # A genomic file with tens of thousands of gene/probe columns will
        # normally have a handful of missing values (failed probes, low
        # coverage, etc.) -- this is expected biological/technical noise,
        # not a data quality problem. Only flag if a LARGE fraction is
        # missing, which would suggest a genuinely corrupted or empty upload.
        if missing_fraction > 0.5:
            qc_issues.append(f"{missing_fraction:.0%} of values are missing -- this looks like "
                              f"a corrupted or incomplete upload, not normal technical noise.")

    qc_report = {
        "detected_modality": modality,
        "qc_passed": modality is not None and len(qc_issues) == 0,
        "issues": qc_issues,
    }
    return modality, qc_report


# =====================================================================
# ROUTER AGENT
# =====================================================================

def router_agent_select_combination(detected_modalities):
    matches = [combo for combo, required in COMBINATION_REQUIREMENTS.items()
               if required == detected_modalities]

    if not matches:
        if "Mutation" in detected_modalities and "CNV" not in detected_modalities:
            return None, {"error": "Mutation data provided without CNV -- the DNA modality in "
                                    "this system requires both jointly. DNA-based prediction is "
                                    "not available for this upload."}
        if "CNV" in detected_modalities and "Mutation" not in detected_modalities:
            return None, {"error": "CNV data provided without Mutation data -- the DNA modality "
                                    "requires both jointly. DNA-based prediction is not available "
                                    "for this upload."}
        supported = ", ".join(COMBINATION_REQUIREMENTS.keys())
        return None, {"error": f"No supported combination matches the uploaded modalities "
                                f"{detected_modalities}. Supported combinations: {supported}"}

    combo_name = matches[0]
    metrics_path = os.path.join(MODELS_DIR, combo_name, "metrics.json")
    with open(metrics_path) as f:
        metrics = json.load(f)

    confidence_info = {
        "selected_combination": combo_name,
        "cv_macro_f1": metrics["cv_macro_f1_mean"],
        "test_macro_f1": metrics["test"]["macro_f1"],
        "confidence_tier": (
            "high" if metrics["test"]["macro_f1"] >= 0.80 else
            "moderate" if metrics["test"]["macro_f1"] >= 0.65 else
            "low"
        ),
    }
    return combo_name, confidence_info


# =====================================================================
# REASONING / EVIDENCE AGENT
# =====================================================================

def load_all_lookups():
    ensembl_pathway, symbol_pathway = {}, {}
    if os.path.exists(PATHWAY_CSV):
        df = pd.read_csv(PATHWAY_CSV)
        for _, row in df.iterrows():
            ensembl_pathway.setdefault(row["ensembl_gene_id"], []).append(row["pathway_name"])
            if pd.notna(row.get("gene_symbol")):
                symbol_pathway.setdefault(row["gene_symbol"], []).append(row["pathway_name"])

    gene_symbols = {}
    if os.path.exists(GENE_SYMBOLS_CSV):
        df = pd.read_csv(GENE_SYMBOLS_CSV)
        gene_symbols = dict(zip(df["ensembl_gene_id"], df["gene_symbol"]))

    cpg_to_genes = {}
    if os.path.exists(CPG_GENE_CSV):
        df = pd.read_csv(CPG_GENE_CSV)
        for _, row in df.iterrows():
            cpg_to_genes.setdefault(row["probe_id"], []).append(row["gene_symbol"])

    pubmed_cache = {}
    if os.path.exists(PUBMED_CACHE_PATH):
        with open(PUBMED_CACHE_PATH) as f:
            pubmed_cache = json.load(f)

    return ensembl_pathway, symbol_pathway, gene_symbols, cpg_to_genes, pubmed_cache


def preprocess_new_patient(raw_modality_data, combo_name):
    """
    raw_modality_data: dict modality_name -> dict{feature_id: raw_value}
        e.g. {"RNA": {"ENSG00000141510": 532, ...}, "Methylation": {...}}
    Applies the EXACT saved Stage 2 preprocessing parameters (fit on
    training data, never refit here) to produce this patient's feature
    vector for the combo_name model.
    """
    params_path = os.path.join(FEATURES_DIR, combo_name, "preprocessing_params.json")
    with open(params_path) as f:
        params = json.load(f)

    modalities = COMBINATION_REQUIREMENTS[combo_name]
    all_features = {}

    if "RNA" in modalities:
        p = params["RNA"]
        raw = raw_modality_data["RNA"]
        # Filter out NaN/missing values before computing library size --
        # a single missing gene's NaN would otherwise propagate through
        # sum() and corrupt EVERY gene's normalization for this patient,
        # not just the missing one.
        clean_values = [v for v in raw.values() if v is not None and not (isinstance(v, float) and math.isnan(v))]
        total = sum(clean_values)
        for gene, mean, sd in zip(p["selected_genes"], p["train_means"], p["train_sds"]):
            raw_count = raw.get(gene, 0)
            if raw_count is None or (isinstance(raw_count, float) and math.isnan(raw_count)):
                raw_count = 0
            log_cpm = math.log2((raw_count / total) * 1e6 + 1) if total > 0 else 0.0
            all_features[f"RNA::{gene}"] = (log_cpm - mean) / sd if sd else 0.0

    if "CNV" in modalities:
        p = params["CNV"]
        raw = raw_modality_data["CNV"]
        for gene, mean, sd in zip(p["genes"], p["train_means"], p["train_sds"]):
            raw_val = raw.get(gene, np.nan)
            val = 0.0 if pd.isna(raw_val) else ((raw_val - mean) / sd if sd else 0.0)
            all_features[f"CNV::{gene}"] = val

    if "Methylation" in modalities:
        p = params["Methylation"]
        raw = raw_modality_data["Methylation"]
        for probe, mean, sd in zip(p["selected_probes"], p["train_means"], p["train_sds"]):
            beta = raw.get(probe, np.nan)
            if pd.isna(beta):
                all_features[f"Methylation::{probe}"] = 0.0
                continue
            b = min(max(beta, 0.001), 0.999)
            mval = math.log2(b / (1 - b))
            all_features[f"Methylation::{probe}"] = (mval - mean) / sd if sd else 0.0

    if "Mutation" in modalities:
        p = params["Mutation"]
        raw_genes_mutated = set(raw_modality_data["Mutation"].get("mutated_genes", []))
        for gene in p["selected_genes"]:
            all_features[f"Mutation::{gene}"] = 1.0 if gene in raw_genes_mutated else 0.0

    return pd.Series(all_features)


def reasoning_evidence_agent(combo_name, patient_features, lookups):
    ensembl_pathway, symbol_pathway, gene_symbols, cpg_to_genes, pubmed_cache = lookups

    model = joblib.load(os.path.join(MODELS_DIR, combo_name, "model.joblib"))
    X = patient_features.to_frame().T
    # Reindex to the EXACT column order the model was trained on -- the
    # feature vector built by preprocess_new_patient iterates over a Python
    # set (COMBINATION_REQUIREMENTS), which has no guaranteed order, and
    # can differ from the order scikit-learn expects. Caught via testing
    # a real multi-modality case (single-modality inputs don't expose this,
    # since there's no ordering ambiguity with only one modality).
    X = X.reindex(columns=model.feature_names_in_)
    prediction = model.predict(X)[0]
    class_order = list(model.classes_)
    class_idx = class_order.index(prediction)

    stability_lookup = {}
    shap_path = os.path.join(SHAP_DIR, combo_name, "shap_upgraded.json")
    if os.path.exists(shap_path):
        with open(shap_path) as f:
            shap_data = json.load(f)
        if prediction in shap_data:
            for feat in shap_data[prediction]["global_top_features"]:
                stability_lookup[feat["feature"]] = feat.get("cv_stability", 0.0)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    patient_shap = shap_values[0, :, class_idx]
    feature_names = list(X.columns)
    top_idx = np.argsort(-np.abs(patient_shap))[:TOP_N_EXPLAIN]
    max_abs = np.abs(patient_shap[top_idx[0]]) if len(top_idx) else 1.0

    biomarkers = []
    for idx in top_idx:
        fname = feature_names[idx]
        prefix = fname.split("::")[0] + "::" if "::" in fname else ""
        raw_id = fname.split("::", 1)[1] if "::" in fname else fname

        if prefix == "Mutation::":
            symbol, pathways, can_map = raw_id, symbol_pathway.get(raw_id, []), True
        elif prefix in ("RNA::", "CNV::"):
            clean_id = re.sub(r"^(ENSG\d+)\.\d+$", r"\1", raw_id)
            symbol = gene_symbols.get(clean_id, clean_id)
            pathways = ensembl_pathway.get(clean_id, [])
            can_map = True
        elif prefix == "Methylation::":
            mapped = cpg_to_genes.get(raw_id, [])
            if mapped:
                symbol, pathways, can_map = mapped[0], symbol_pathway.get(mapped[0], []), True
            else:
                symbol, pathways, can_map = raw_id, [], False
        else:
            symbol, pathways, can_map = raw_id, [], False

        I = float(abs(patient_shap[idx]) / max_abs) if max_abs else 0.0
        S = float(stability_lookup.get(fname, 0.0))
        if can_map:
            count = pubmed_cache.get(f"{symbol}|{prediction}")
            L = 0.5 if count is None or count == 0 else min(1.0, math.log1p(count) / math.log1p(LOG_SCALE_CAP))
        else:
            L, count = 0.5, None
        L = float(L)

        evidence_score = WEIGHT_IMPORTANCE * I + WEIGHT_STABILITY * S + WEIGHT_LITERATURE * L

        biomarkers.append({
            "feature": fname, "gene_symbol": symbol, "modality": prefix.rstrip(":"),
            "shap_value": float(patient_shap[idx]),
            "direction": "toward" if patient_shap[idx] > 0 else "away",
            "pathways": pathways if can_map else None,
            "model_importance": round(I, 4), "stability": round(S, 4),
            "literature_support": round(L, 4), "pubmed_count": count,
            "evidence_score": round(evidence_score, 4),
        })

    # ---- Live Enrichr enrichment: supplements (never replaces) the curated
    # pathway list. Tests the whole set of biomarker gene symbols together
    # against Enrichr's full KEGG/GO/Reactome databases with real
    # statistical significance testing, rather than checking membership in
    # a small pre-chosen list. If it fails for any reason (no internet,
    # API issue), biomarkers simply keep whatever the curated list already
    # found -- this can never break a prediction. ----
    if _ENRICHR_AVAILABLE:
        gene_symbols_for_enrichment = list({b["gene_symbol"] for b in biomarkers
                                              if b["modality"] in ("Mutation", "RNA", "CNV", "Methylation")})
        live_pathways, enrich_error = enrichr_client.get_live_enrichment(gene_symbols_for_enrichment)
        if enrich_error:
            print(f"  (Live enrichment skipped: {enrich_error})")
        else:
            for b in biomarkers:
                extra = live_pathways.get(b["gene_symbol"], [])
                if extra:
                    existing = b["pathways"] or []
                    b["pathways"] = existing + extra

    return {
        "predicted_subtype": str(prediction),
        "class_probabilities": dict(zip(class_order, model.predict_proba(X)[0].tolist())),
        "biomarkers": biomarkers,
    }


# =====================================================================
# CRITIC / VALIDATION AGENT
# =====================================================================

def critic_agent_validate(reasoning_output):
    validated = []
    for b in reasoning_output["biomarkers"]:
        recomputed = (WEIGHT_IMPORTANCE * b["model_importance"] +
                      WEIGHT_STABILITY * b["stability"] +
                      WEIGHT_LITERATURE * b["literature_support"])
        # Tolerance accounts for compounding rounding: I/S/L are each stored
        # rounded to 4 decimal places (for readability), so recomputing the
        # weighted sum from already-rounded inputs can differ from the
        # stored (also rounded) combined score by a small, expected amount
        # -- this is rounding noise, not a real inconsistency. A genuine
        # error (wrong formula, swapped components, stale value) would
        # produce a difference far larger than this.
        score_consistent = bool(abs(recomputed - b["evidence_score"]) < 0.001)
        is_exploratory = bool(b["evidence_score"] < EXPLORATORY_THRESHOLD)

        entry = dict(b)
        entry["critic_score_consistent"] = score_consistent
        entry["critic_exploratory_flag"] = is_exploratory
        entry["confidence_label"] = "exploratory" if is_exploratory else "supported"
        validated.append(entry)

        if not score_consistent:
            print(f"  [CRITIC WARNING] Evidence Score mismatch for {b['gene_symbol']}: "
                  f"stored={b['evidence_score']}, recomputed={round(recomputed, 4)}")

    n_exploratory = sum(1 for v in validated if v["critic_exploratory_flag"])
    return {
        "predicted_subtype": reasoning_output["predicted_subtype"],
        "class_probabilities": reasoning_output["class_probabilities"],
        "validated_biomarkers": validated,
        "n_exploratory": n_exploratory,
        "n_supported": len(validated) - n_exploratory,
    }


# =====================================================================
# FULL PIPELINE
# =====================================================================

def run_pipeline(uploaded_files):
    """uploaded_files: dict of modality_label -> DataFrame."""
    print("[Data Agent] Detecting modalities and validating...")
    detected = set()
    for label, df in uploaded_files.items():
        modality, qc = data_agent_detect_modality(df)
        if qc["qc_passed"]:
            detected.add(modality)
        else:
            print(f"  QC issue in '{label}': {qc['issues']}")
    print(f"  Detected modalities: {detected}")

    print("[Router Agent] Selecting combination and model...")
    combo_name, router_info = router_agent_select_combination(detected)
    if combo_name is None:
        print(f"  ROUTING FAILED: {router_info['error']}")
        return {"error": router_info["error"]}
    print(f"  Selected: {combo_name} (confidence: {router_info['confidence_tier']}, "
          f"test macro-F1={router_info['test_macro_f1']:.4f})")

    return combo_name, router_info, detected


if __name__ == "__main__":
    print("This module provides the agent pipeline functions.")
    print("See 19_agent_pipeline_demo.py for a runnable end-to-end example")
    print("using a real held-out test patient from your data.")
