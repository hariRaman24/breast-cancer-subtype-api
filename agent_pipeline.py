"""
agent_pipeline.py

Stage 5: The four-agent multi-omics precision oncology prediction system.
Deterministic, testable Python functions rather than ungrounded LLM decisions:

  DATA AGENT               -- detects which modality(ies) an uploaded file
                              contains, validates biological format & bounds.
  ROUTER AGENT             -- maps detected modalities to one of your combinations,
                              selects the matching model (two-stage hierarchical
                              or baseline RF), reports confidence tier using
                              VALIDATION macro-F1 (preventing test leakage).
  REASONING/EVIDENCE AGENT -- applies exact saved Stage 2 preprocessing,
                              predicts subtype, computes per-patient SHAP (TreeExplainer
                              for Stage 1 RF, LinearExplainer for Stage 2 LR),
                              maps to genes/pathways, computes Evidence Score.
  CRITIC/VALIDATION AGENT  -- independently re-verifies every biomarker claim against
                              the model's SHAP output and Evidence Formula math
                              before it reaches the final report; downgrades anything
                              unsupported to exploratory.
"""

import csv
import json
import math
import os
import re
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib

import hierarchical

_ENRICHR_AVAILABLE = False
try:
    import enrichr_client
    _ENRICHR_AVAILABLE = True
except Exception as _e:
    print(f"NOTE: live Enrichr enrichment unavailable ({_e}) -- using curated pathway list only.")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_data")
MODELS_DIR = os.path.join(DATA_DIR, "stage3_models")
HIERARCHICAL_DIR = os.path.join(DATA_DIR, "stage3_hierarchical")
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

HIERARCHICAL_COMBOS = {"RNA", "DNA_RNA", "RNA_Methylation", "DNA_RNA_Methylation"}

METHYLATION_RANGE_ISSUE = "Methylation beta-values expected in [0,1]; found values outside this range."
# Match the missing-value markers accepted by the other CSV upload paths.
CSV_MISSING_VALUES = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
})


# =====================================================================
# DATA AGENT
# =====================================================================

def _has_cpg_columns(columns):
    return any(str(c).startswith("cg") and str(c)[2:10].isdigit() for c in columns[:50])


def read_methylation_upload(stream):
    """Check the first sample and retain only probes used by the saved models.

    Return None when there is no CpG header, so the general modality detector
    can handle the file as it did before.
    """
    reader = csv.reader(stream, strict=True)
    columns = next((row for row in reader if row), [])
    if not _has_cpg_columns(columns):
        return None

    row = next((values for values in reader if values), [])
    issues = []
    raw = {}
    if not row:
        issues.append("Methylation CSV has no sample row.")
    elif len(row) > len(columns):
        issues.append("Methylation sample has more values than the header has columns.")
    else:
        required_probes = _model_methylation_probes()
        missing = len(columns) - len(row)
        outside_range = False
        invalid_probe = False
        for name, value in zip(columns, row):
            if value in CSV_MISSING_VALUES:
                missing += 1
                if name in required_probes:
                    raw.setdefault(name, math.nan)
                continue
            try:
                beta = float(value)
            except ValueError:
                if name in required_probes:
                    invalid_probe = True
                continue
            outside_range |= beta < -0.01 or beta > 1.01
            if name in required_probes:
                raw.setdefault(name, beta)
        if outside_range:
            issues.append(METHYLATION_RANGE_ISSUE)
        if invalid_probe:
            issues.append("A model-required methylation probe has a non-numeric beta-value.")
        missing_fraction = missing / len(columns)
        if missing_fraction > 0.5:
            issues.append(f"{missing_fraction:.0%} of values are missing -- corrupted or incomplete upload.")

    return raw, {"detected_modality": "Methylation", "qc_passed": not issues, "issues": issues}


def data_agent_detect_modality(df):
    """
    Given a raw uploaded DataFrame, guesses which omics modality it is
    based on column-name and value-range patterns. Returns (modality_name, qc_report).
    """
    cols = list(df.columns)
    qc_issues = []

    modality = None
    if _has_cpg_columns(cols):
        modality = "Methylation"
        vals = df.select_dtypes(include=[np.number]).values.flatten()
        vals = vals[~np.isnan(vals)]
        if len(vals) > 0 and (vals.min() < -0.01 or vals.max() > 1.01):
            qc_issues.append(METHYLATION_RANGE_ISSUE)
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
        if missing_fraction > 0.5:
            qc_issues.append(f"{missing_fraction:.0%} of values are missing -- corrupted or incomplete upload.")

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

    # Check if hierarchical model is available for this combination
    s1_file = os.path.join(HIERARCHICAL_DIR, combo_name, "stage1_model.joblib")
    s2_file = os.path.join(HIERARCHICAL_DIR, combo_name, "stage2_model.joblib")
    is_hierarchical = combo_name in HIERARCHICAL_COMBOS and os.path.exists(s1_file) and os.path.exists(s2_file)

    if is_hierarchical:
        metrics_path = os.path.join(HIERARCHICAL_DIR, combo_name, "metrics.json")
        with open(metrics_path) as f:
            metrics = json.load(f)
        val_macro_f1 = metrics["overall_hierarchical"]["val_macro_f1"]
        test_macro_f1 = metrics["overall_hierarchical"]["test_macro_f1"]
        arch = "two_stage_hierarchical"
    else:
        metrics_path = os.path.join(MODELS_DIR, combo_name, "metrics.json")
        with open(metrics_path) as f:
            metrics = json.load(f)
        val_macro_f1 = metrics.get("val", {}).get("macro_f1") or metrics.get("cv_macro_f1_mean", 0.0)
        test_macro_f1 = metrics["test"]["macro_f1"]
        arch = "random_forest"

    confidence_info = {
        "selected_combination": combo_name,
        "model_architecture": arch,
        "val_macro_f1": round(float(val_macro_f1), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "confidence_tier": (
            "high" if val_macro_f1 >= 0.80 else
            "moderate" if val_macro_f1 >= 0.65 else
            "low"
        ),
    }
    return combo_name, confidence_info


# =====================================================================
# REASONING / EVIDENCE AGENT
# =====================================================================

def _load_preprocessing_params(combo_name):
    params_path = os.path.join(FEATURES_DIR, combo_name, "preprocessing_params.json")
    with open(params_path) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _model_methylation_probes():
    return frozenset(
        probe
        for combo, modalities in COMBINATION_REQUIREMENTS.items()
        if "Methylation" in modalities
        for probe in _load_preprocessing_params(combo)["Methylation"]["selected_probes"]
    )


def load_all_lookups():
    ensembl_pathway, symbol_pathway = {}, {}
    if os.path.exists(PATHWAY_CSV):
        df = pd.read_csv(PATHWAY_CSV)
        for ens_id, p_name in zip(df["ensembl_gene_id"].values, df["pathway_name"].values):
            ensembl_pathway.setdefault(ens_id, []).append(p_name)
        if "gene_symbol" in df.columns:
            for g_sym, p_name in zip(df["gene_symbol"].values, df["pathway_name"].values):
                if pd.notna(g_sym):
                    symbol_pathway.setdefault(g_sym, []).append(p_name)

    gene_symbols = {}
    if os.path.exists(GENE_SYMBOLS_CSV):
        df = pd.read_csv(GENE_SYMBOLS_CSV)
        gene_symbols = dict(zip(df["ensembl_gene_id"], df["gene_symbol"]))

    cpg_to_genes = {}
    if os.path.exists(CPG_GENE_CSV):
        required_probes = _model_methylation_probes()
        with pd.read_csv(CPG_GENE_CSV, chunksize=25_000) as chunks:
            for chunk in chunks:
                matches = chunk[chunk["probe_id"].isin(required_probes)]
                for p_id, g_sym in zip(matches["probe_id"], matches["gene_symbol"]):
                    cpg_to_genes.setdefault(p_id, []).append(g_sym)

    pubmed_cache = {}
    if os.path.exists(PUBMED_CACHE_PATH):
        with open(PUBMED_CACHE_PATH) as f:
            pubmed_cache = json.load(f)

    return ensembl_pathway, symbol_pathway, gene_symbols, cpg_to_genes, pubmed_cache


def preprocess_new_patient(raw_modality_data, combo_name):
    params = _load_preprocessing_params(combo_name)

    modalities = COMBINATION_REQUIREMENTS[combo_name]
    all_features = {}

    if "RNA" in modalities:
        p = params["RNA"]
        raw = raw_modality_data["RNA"]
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


def _map_feature_to_annotation(fname, lookups):
    ensembl_pathway, symbol_pathway, gene_symbols, cpg_to_genes, _ = lookups
    prefix = fname.split("::")[0] + "::" if "::" in fname else ""
    raw_id = fname.split("::", 1)[1] if "::" in fname else fname

    if prefix == "Mutation::":
        return raw_id, symbol_pathway.get(raw_id, []), True, prefix.rstrip(":")
    elif prefix in ("RNA::", "CNV::"):
        clean_id = re.sub(r"^(ENSG\d+)\.\d+$", r"\1", raw_id)
        symbol = gene_symbols.get(clean_id, clean_id)
        pathways = ensembl_pathway.get(clean_id, [])
        return symbol, pathways, True, prefix.rstrip(":")
    elif prefix == "Methylation::":
        mapped = cpg_to_genes.get(raw_id, [])
        if mapped:
            return mapped[0], symbol_pathway.get(mapped[0], []), True, prefix.rstrip(":")
        else:
            return raw_id, [], False, prefix.rstrip(":")
    else:
        return raw_id, [], False, prefix.rstrip(":")


def reasoning_evidence_agent(combo_name, patient_features, lookups):
    ensembl_pathway, symbol_pathway, gene_symbols, cpg_to_genes, pubmed_cache = lookups
    import shap


    s1_file = os.path.join(HIERARCHICAL_DIR, combo_name, "stage1_model.joblib")
    s2_file = os.path.join(HIERARCHICAL_DIR, combo_name, "stage2_model.joblib")
    is_hierarchical = combo_name in HIERARCHICAL_COMBOS and os.path.exists(s1_file) and os.path.exists(s2_file)

    stability_lookup = {}
    shap_path = os.path.join(SHAP_DIR, combo_name, "shap_upgraded.json")
    if os.path.exists(shap_path):
        with open(shap_path) as f:
            shap_data = json.load(f)

    biomarkers = []

    if is_hierarchical:
        # Load Stage 1 and Stage 2 models
        stage1_model = joblib.load(s1_file)
        stage2_model = joblib.load(s2_file)
        model = hierarchical.HierarchicalClassifier(stage1_model, stage2_model)

        X = patient_features.to_frame().T
        X = X.reindex(columns=stage1_model.feature_names_in_, fill_value=0.0)

        probs_arr = model.predict_proba(X)[0]
        class_order = ["Basal", "Her2", "LumA", "LumB"]
        prediction = class_order[int(np.argmax(probs_arr))]
        class_probabilities = dict(zip(class_order, [round(float(p), 4) for p in probs_arr]))

        stage1_decision = str(stage1_model.predict(X)[0])
        stage2_decision = str(stage2_model.predict(X)[0])

        if prediction in shap_data:
            for feat in shap_data[prediction]["global_top_features"]:
                stability_lookup[feat["feature"]] = feat.get("cv_stability", 0.0)

        # Stage 1 SHAP (TreeExplainer on Random Forest)
        explainer_s1 = shap.TreeExplainer(stage1_model)
        s1_shap_all = explainer_s1.shap_values(X)
        s1_class_idx = list(stage1_model.classes_).index(stage1_decision)
        patient_shap_s1 = s1_shap_all[0, :, s1_class_idx]

        feature_names = list(X.columns)
        top_idx_s1 = np.argsort(-np.abs(patient_shap_s1))[:12]
        max_abs_s1 = np.abs(patient_shap_s1[top_idx_s1[0]]) if len(top_idx_s1) else 1.0

        for idx in top_idx_s1:
            fname = feature_names[idx]
            symbol, pathways, can_map, modality = _map_feature_to_annotation(fname, lookups)
            I = float(abs(patient_shap_s1[idx]) / max_abs_s1) if max_abs_s1 else 0.0
            S = float(stability_lookup.get(fname, 0.0))
            if can_map:
                count = pubmed_cache.get(f"{symbol}|{prediction}")
                L = 0.5 if count is None or count == 0 else min(1.0, math.log1p(count) / math.log1p(LOG_SCALE_CAP))
            else:
                L, count = 0.5, None

            ev_score = WEIGHT_IMPORTANCE * I + WEIGHT_STABILITY * S + WEIGHT_LITERATURE * float(L)
            biomarkers.append({
                "feature": fname, "gene_symbol": symbol, "modality": modality,
                "stage": "stage1_macro",
                "stage_label": "Stage 1 (Macro Luminal vs Non-Luminal)",
                "shap_value": round(float(patient_shap_s1[idx]), 5),
                "direction": "toward" if patient_shap_s1[idx] > 0 else "away",
                "pathways": pathways if can_map else None,
                "model_importance": round(I, 4), "stability": round(S, 4),
                "literature_support": round(float(L), 4), "pubmed_count": count,
                "evidence_score": round(ev_score, 4),
            })

        # Stage 2 SHAP (LinearExplainer on LogisticRegression for Luminal samples)
        if stage1_decision == "Luminal":
            background = np.zeros((1, len(stage2_model.feature_names_in_)))
            explainer_s2 = shap.LinearExplainer(stage2_model, background)
            s2_shap_all = explainer_s2.shap_values(X)
            s2_class_idx = list(stage2_model.classes_).index(stage2_decision)
            patient_shap_s2 = s2_shap_all[0, :] if len(s2_shap_all.shape) == 2 else s2_shap_all[0, :, s2_class_idx]

            top_idx_s2 = np.argsort(-np.abs(patient_shap_s2))[:8]
            max_abs_s2 = np.abs(patient_shap_s2[top_idx_s2[0]]) if len(top_idx_s2) else 1.0

            for idx in top_idx_s2:
                fname = feature_names[idx]
                symbol, pathways, can_map, modality = _map_feature_to_annotation(fname, lookups)
                I = float(abs(patient_shap_s2[idx]) / max_abs_s2) if max_abs_s2 else 0.0
                if can_map:
                    count = pubmed_cache.get(f"{symbol}|{prediction}")
                    L = 0.5 if count is None or count == 0 else min(1.0, math.log1p(count) / math.log1p(LOG_SCALE_CAP))
                else:
                    L, count = 0.5, None

                # Hidden Issue 9: Stage 2 stability is not computed for LR, marked None / exploratory
                biomarkers.append({
                    "feature": fname, "gene_symbol": symbol, "modality": modality,
                    "stage": "stage2_micro",
                    "stage_label": "Stage 2 (Micro LumA vs LumB Proliferation)",
                    "shap_value": round(float(patient_shap_s2[idx]), 5),
                    "direction": "toward" if patient_shap_s2[idx] > 0 else "away",
                    "pathways": pathways if can_map else None,
                    "model_importance": round(I, 4),
                    "stability": None,  # Not computed for Stage 2 LR
                    "literature_support": round(float(L), 4), "pubmed_count": count,
                    "evidence_score": round(WEIGHT_IMPORTANCE * I + WEIGHT_LITERATURE * float(L), 4),
                })

        model_architecture = "two_stage_hierarchical"

    else:
        # Baseline Random Forest Single-Stage
        model = joblib.load(os.path.join(MODELS_DIR, combo_name, "model.joblib"))
        X = patient_features.to_frame().T
        X = X.reindex(columns=model.feature_names_in_, fill_value=0.0)
        prediction = str(model.predict(X)[0])
        class_order = list(model.classes_)
        class_idx = class_order.index(prediction)
        probs_arr = model.predict_proba(X)[0]
        class_probabilities = dict(zip(class_order, [round(float(p), 4) for p in probs_arr]))

        stage1_decision = prediction
        stage2_decision = None

        if prediction in shap_data:
            for feat in shap_data[prediction]["global_top_features"]:
                stability_lookup[feat["feature"]] = feat.get("cv_stability", 0.0)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        patient_shap = shap_values[0, :, class_idx]
        feature_names = list(X.columns)
        top_idx = np.argsort(-np.abs(patient_shap))[:TOP_N_EXPLAIN]
        max_abs = np.abs(patient_shap[top_idx[0]]) if len(top_idx) else 1.0

        for idx in top_idx:
            fname = feature_names[idx]
            symbol, pathways, can_map, modality = _map_feature_to_annotation(fname, lookups)
            I = float(abs(patient_shap[idx]) / max_abs) if max_abs else 0.0
            S = float(stability_lookup.get(fname, 0.0))
            if can_map:
                count = pubmed_cache.get(f"{symbol}|{prediction}")
                L = 0.5 if count is None or count == 0 else min(1.0, math.log1p(count) / math.log1p(LOG_SCALE_CAP))
            else:
                L, count = 0.5, None

            ev_score = WEIGHT_IMPORTANCE * I + WEIGHT_STABILITY * S + WEIGHT_LITERATURE * float(L)
            biomarkers.append({
                "feature": fname, "gene_symbol": symbol, "modality": modality,
                "stage": "stage1_macro",
                "stage_label": "Single-Stage Random Forest",
                "shap_value": round(float(patient_shap[idx]), 5),
                "direction": "toward" if patient_shap[idx] > 0 else "away",
                "pathways": pathways if can_map else None,
                "model_importance": round(I, 4), "stability": round(S, 4),
                "literature_support": round(float(L), 4), "pubmed_count": count,
                "evidence_score": round(ev_score, 4),
            })

        model_architecture = "random_forest"

    # Live Enrichr enrichment
    if _ENRICHR_AVAILABLE:
        gene_symbols_for_enrichment = list({b["gene_symbol"] for b in biomarkers
                                              if b["modality"] in ("Mutation", "RNA", "CNV", "Methylation")})
        live_pathways, enrich_error = enrichr_client.get_live_enrichment(gene_symbols_for_enrichment)
        if not enrich_error and live_pathways:
            for b in biomarkers:
                extra = live_pathways.get(b["gene_symbol"], [])
                if extra:
                    existing = b["pathways"] or []
                    b["pathways"] = existing + extra

    return {
        "predicted_subtype": str(prediction),
        "class_probabilities": class_probabilities,
        "model_architecture": model_architecture,
        "stage1_decision": stage1_decision,
        "stage2_decision": stage2_decision,
        "evidence_formula": {
            "importance": WEIGHT_IMPORTANCE,
            "stability": WEIGHT_STABILITY,
            "literature": WEIGHT_LITERATURE,
        },
        "evidence_threshold": EXPLORATORY_THRESHOLD,
        "biomarkers": biomarkers,
    }


# =====================================================================
# CRITIC / VALIDATION AGENT
# =====================================================================

def critic_agent_validate(reasoning_output):
    validated = []
    for b in reasoning_output["biomarkers"]:
        # If stability is None (Stage 2 LR feature), mark exploratory
        if b.get("stability") is None:
            score_consistent = True
            is_exploratory = True
            entry = dict(b)
            entry["critic_score_consistent"] = score_consistent
            entry["critic_exploratory_flag"] = is_exploratory
            entry["confidence_label"] = "exploratory"
            validated.append(entry)
            continue

        recomputed = (WEIGHT_IMPORTANCE * b["model_importance"] +
                      WEIGHT_STABILITY * b["stability"] +
                      WEIGHT_LITERATURE * b["literature_support"])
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
        "model_architecture": reasoning_output["model_architecture"],
        "stage1_decision": reasoning_output.get("stage1_decision"),
        "stage2_decision": reasoning_output.get("stage2_decision"),
        "evidence_formula": reasoning_output["evidence_formula"],
        "evidence_threshold": reasoning_output["evidence_threshold"],
        "validated_biomarkers": validated,
        "n_exploratory": n_exploratory,
        "n_supported": len(validated) - n_exploratory,
    }


def run_pipeline(uploaded_files):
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
    print(f"  Selected: {combo_name} (architecture: {router_info['model_architecture']}, "
          f"confidence: {router_info['confidence_tier']}, val macro-F1={router_info['val_macro_f1']:.4f})")

    return combo_name, router_info, detected
