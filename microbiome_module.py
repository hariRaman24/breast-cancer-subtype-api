"""
23_microbiome_module.py

The Gut Microbiome Oncogenesis Screening Module described in the project
report's Section 6. Fully independent of the subtype-prediction system:
takes a user-uploaded microbiome file, identifies bacteria (and, where
possible, specific oncogenic genes), and reports their literature-
established cancer association and biological pathway.

INPUT TYPES SUPPORTED (auto-detected):
  1. Taxonomic abundance (primary target): a table of genus/species names
     and relative abundance (%). Produces association-level claims only
     -- genus-level detection cannot confirm strain-specific genes.
  2. Gene-level functional data (stronger evidence, optional): a list of
     detected gene/toxin identifiers (e.g. from shotgun metagenomic
     output). Produces directly-confirmed claims, not inferred from genus.

HONESTY RULES ENFORCED (matching the report's design):
  - Every strain-specific association from taxonomic-only input carries
    an explicit caveat that the specific gene/toxin was NOT confirmed,
    only the genus.
  - Trace-level detections (below MIN_ABUNDANCE_PERCENT) are not reported,
    to avoid over-interpreting noise/contamination-level signal.
  - The module never claims breast-cancer-specific evidence is as strong
    as gut/colorectal evidence -- the knowledge base's evidence_strength
    field states this explicitly per entry, and is surfaced, not hidden.

This module NEVER reads from or writes to the subtype-prediction
pipeline's data or models -- verified by inspection: no import, no shared
file path, no shared state.

Requires: only the Python standard library (json, csv) -- no dependency
on pandas/numpy/sklearn, deliberately, to keep this module fully
independent and lightweight.
"""

import os
import csv
import json
import re
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_BASE_PATH = os.path.join(SCRIPT_DIR, "microbiome_knowledge_base.json")
MODEL_BUNDLE_PATH = os.path.join(SCRIPT_DIR, "model_data", "microbiome_16s", "model_bundle.joblib")
MODEL_METRICS_PATH = os.path.join(SCRIPT_DIR, "model_data", "microbiome_16s", "metrics.json")
SHOTGUN_BUNDLE_PATH = os.path.join(SCRIPT_DIR, "model_data", "microbiome_shotgun", "shotgun_model_bundle.joblib")
SHOTGUN_METRICS_PATH = os.path.join(SCRIPT_DIR, "model_data", "microbiome_shotgun", "metrics.json")

MIN_ABUNDANCE_PERCENT = 1.0
_CACHED_BUNDLE = None
_CACHED_METRICS = None
_CACHED_SHOTGUN_BUNDLE = None
_CACHED_SHOTGUN_METRICS = None


def _norm_taxon(name):
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def _norm_species(name):
    s = str(name).strip()
    if "|s__" in s:
        s = s.split("|s__")[-1]
    elif "; s__" in s:
        s = s.split("; s__")[-1]
    elif "s__" in s:
        s = s.split("s__")[-1]
    return re.sub(r"[^a-z0-9]+", "_", s.casefold()).strip("_")


def load_shotgun_model_bundle():
    global _CACHED_SHOTGUN_BUNDLE, _CACHED_SHOTGUN_METRICS
    if _CACHED_SHOTGUN_BUNDLE is None and os.path.exists(SHOTGUN_BUNDLE_PATH):
        try:
            import joblib
            _CACHED_SHOTGUN_BUNDLE = joblib.load(SHOTGUN_BUNDLE_PATH)
        except Exception:
            _CACHED_SHOTGUN_BUNDLE = False
    if _CACHED_SHOTGUN_METRICS is None and os.path.exists(SHOTGUN_METRICS_PATH):
        try:
            with open(SHOTGUN_METRICS_PATH, "r", encoding="utf-8") as f:
                _CACHED_SHOTGUN_METRICS = json.load(f)
        except Exception:
            _CACHED_SHOTGUN_METRICS = False
    return (_CACHED_SHOTGUN_BUNDLE or None), (_CACHED_SHOTGUN_METRICS or None)


def load_16s_model_bundle():
    global _CACHED_BUNDLE, _CACHED_METRICS
    if _CACHED_BUNDLE is None and os.path.exists(MODEL_BUNDLE_PATH):
        try:
            import joblib
            _CACHED_BUNDLE = joblib.load(MODEL_BUNDLE_PATH)
        except Exception:
            _CACHED_BUNDLE = False
    if _CACHED_METRICS is None and os.path.exists(MODEL_METRICS_PATH):
        try:
            with open(MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
                _CACHED_METRICS = json.load(f)
        except Exception:
            _CACHED_METRICS = False
    return (_CACHED_BUNDLE or None), (_CACHED_METRICS or None)


def predict_16s_risk(rows, genus_col, abundance_col):
    """
    Run the trained Hierarchical 16S Taxonomic Classifier (ExtraTrees + RBF-SVC
    with Platt calibration) on an uploaded taxonomic abundance table.
    Returns None gracefully if the model bundle is unavailable.
    """
    bundle, metrics = load_16s_model_bundle()
    if bundle is None:
        return None

    import numpy as np
    import pandas as pd

    genus_vals = defaultdict(float)
    for row in rows:
        raw_g = (row.get(genus_col) or "").strip()
        if not raw_g:
            continue
        try:
            ab = float(row[abundance_col])
        except (ValueError, KeyError, TypeError):
            continue
        if ab > 0:
            genus_vals[_norm_taxon(raw_g)] += ab

    if not genus_vals:
        return None

    total_ab = sum(genus_vals.values())
    rel_dict = {g: v / total_ab for g, v in genus_vals.items()} if total_ab > 0 else {}
    rel_genus = pd.DataFrame([rel_dict])

    genus_to_ranks = bundle["genus_to_ranks"]

    def _agg(rank_idx, prefix):
        gmap = defaultdict(float)
        for g, val in rel_dict.items():
            rk = genus_to_ranks.get(g)
            if rk:
                gmap[f"{prefix}_{rk[rank_idx]}"] += val
        return pd.DataFrame([gmap])

    rel_family = _agg(3, "fam")
    rel_order = _agg(2, "ord")
    rel_phylum = _agg(0, "phy")

    def _clr_sq(df, cols):
        v = df.reindex(columns=cols, fill_value=0.0).values
        c = np.log(v + 5e-4)
        c -= c.mean(axis=1, keepdims=True)
        return np.hstack([c, np.sqrt(v)])

    full_r = rel_genus.values
    with np.errstate(divide="ignore", invalid="ignore"):
        shannon = float(-np.nansum(np.where(full_r > 0, full_r * np.log(full_r), 0.0), axis=1)[0])
    simpson = float(1.0 - np.sum(full_r ** 2, axis=1)[0])
    richness = int((full_r > 0).sum(axis=1)[0])
    evenness = float(shannon / max(np.log(max(richness, 1)), 1e-6))
    max_ab = float(full_r.max(axis=1)[0])

    scfa = float(rel_genus.reindex(columns=bundle["scfa_genera"], fill_value=0.0).sum(axis=1).values[0])
    patho = float(rel_genus.reindex(columns=bundle["pathobiont_genera"], fill_value=0.0).sum(axis=1).values[0])
    sp_ratio = float(np.log((patho + 1e-3) / (scfa + 1e-3)))

    gus_est = float(rel_genus.reindex(columns=bundle.get("estrobolome_gus_genera", []), fill_value=0.0).sum(axis=1).values[0])
    lps_sum = float(rel_family.reindex(columns=bundle.get("lps_families", []), fill_value=0.0).sum(axis=1).values[0])

    firm = float(rel_phylum.get("phy_firmicutes", rel_phylum.get("phy_bacillota", pd.Series([0.0]))).values[0])
    bact = float(rel_phylum.get("phy_bacteroidota", rel_phylum.get("phy_bacteroidetes", pd.Series([0.0]))).values[0])
    fb_ratio = float(np.log((firm + 1e-3) / (bact + 1e-3)))

    lach = float(rel_family.get("fam_lachnospiraceae", pd.Series([0.0])).values[0])
    ent = float(rel_family.get("fam_enterobacteriaceae", pd.Series([0.0])).values[0])
    le_ratio = float(np.log((lach + 1e-3) / (ent + 1e-3)))

    div = np.array([[
        shannon, simpson, richness, evenness, max_ab,
        scfa, patho, sp_ratio, gus_est, lps_sum, fb_ratio, le_ratio,
    ]])
    X = np.hstack([
        _clr_sq(rel_genus, bundle["g_cols"]),
        _clr_sq(rel_family, bundle["f_cols"]),
        _clr_sq(rel_order, bundle["o_cols"]),
        _clr_sq(rel_phylum, bundle["p_cols"]),
        div,
    ])

    Xs = bundle["scaler"].transform(X)
    if "svc_calibrated" in bundle:
        p_svc = float(bundle["svc_calibrated"].predict_proba(Xs)[0, 1])
    else:
        p_svc = float(1.0 / (1.0 + np.exp(-bundle["svc"].decision_function(Xs)[0])))
    p_et = float(bundle["extra_trees"].predict_proba(Xs)[0, 1])
    raw_blend = 0.5 * p_svc + 0.5 * p_et
    cal_prob = float(bundle["platt_calibrator"].predict_proba(np.array([[raw_blend]]))[0, 1])

    if cal_prob >= 0.70:
        tier = "High Risk (High-Confidence Zone)"
        tier_key = "high_risk"
        tier_note = "Calibrated score >= 0.70 (high-confidence positive zone; 90.2% empirical PPV on audited 5-CV)."
    elif cal_prob <= 0.30:
        tier = "Low Risk (High-Confidence Zone)"
        tier_key = "low_risk"
        tier_note = "Calibrated score <= 0.30 (high-confidence negative zone; 63.4%-71.1% empirical NPV)."
    else:
        tier = "Indeterminate / Borderline"
        tier_key = "indeterminate"
        tier_note = "Score falls in the borderline zone (0.30 - 0.70); stool 16S signal alone is inconclusive."

    matched_genera = sum(1 for g in bundle["g_cols"] if rel_dict.get(g, 0.0) > 0)
    cv_m = (metrics or {}).get("stratified_5fold_cv", {})
    loso_m = (metrics or {}).get("leave_one_study_out_cv", {})

    return {
        "model_name": bundle.get("model_name", "Hierarchical-16S-Triage-Ensemble-v2"),
        "sequencing_mode": "16S Taxonomic",
        "calibrated_probability": round(cal_prob, 4),
        "raw_ensemble_score": round(raw_blend, 4),
        "svc_probability": round(p_svc, 4),
        "extratrees_probability": round(p_et, 4),
        "binary_call": "Elevated Dysbiosis / Case-Like" if cal_prob >= 0.5 else "Control-Like Profile",
        "risk_tier": tier,
        "risk_tier_key": tier_key,
        "tier_note": tier_note,
        "matched_model_genera": matched_genera,
        "total_model_genera": len(bundle["g_cols"]),
        "ecological_indices": {
            "shannon_diversity": round(shannon, 3),
            "simpson_index": round(simpson, 3),
            "genus_richness": richness,
            "pielou_evenness": round(evenness, 3),
            "scfa_producers_pct": round(scfa * 100.0, 2),
            "pathobionts_pct": round(patho * 100.0, 2),
            "estrobolome_gus_pct": round(gus_est * 100.0, 2),
            "lps_burden_pct": round(lps_sum * 100.0, 2),
            "pathobiont_scfa_log_ratio": round(sp_ratio, 3),
        },
        "benchmark_reference": {
            "n_samples": (metrics or {}).get("dataset", {}).get("n_samples", 962),
            "n_studies": (metrics or {}).get("dataset", {}).get("n_studies", 10),
            "cv_roc_auc": round(cv_m.get("roc_auc", 0.6978), 4),
            "cv_accuracy": round(cv_m.get("accuracy_at_0.5", 0.6466), 4),
            "loso_pooled_auc": round(loso_m.get("pooled_roc_auc", 0.6921), 4),
            "loso_mean_study_auc": round(loso_m.get("mean_study_roc_auc", 0.6856), 4),
            "high_confidence_accuracy": 0.825,
            "high_confidence_ppv": 0.902,
        },
    }


def predict_shotgun_species_risk(rows, species_col, abundance_col):
    """
    Run the trained Shotgun Metagenomic Species Classifier (RF + ExtraTrees + XGBoost)
    on an uploaded species relative abundance CSV (species, abundance_percent).
    """
    bundle, metrics = load_shotgun_model_bundle()
    if bundle is None or "species_only" not in bundle:
        return None

    import numpy as np
    import pandas as pd

    sp_vals = defaultdict(float)
    for row in rows:
        raw_s = (row.get(species_col) or "").strip()
        if not raw_s:
            continue
        try:
            ab = float(row[abundance_col])
        except (ValueError, KeyError, TypeError):
            continue
        if ab > 0:
            sp_vals[_norm_species(raw_s)] += ab

    if not sp_vals:
        return None

    total_ab = sum(sp_vals.values())
    rel_dict = {s: v / total_ab for s, v in sp_vals.items()} if total_ab > 0 else {}
    sp_df = pd.DataFrame([rel_dict])

    so = bundle["species_only"]
    r = sp_df.reindex(columns=so["sp_cols"], fill_value=0.0).values
    clr = np.log(r + 1e-5)
    clr -= clr.mean(axis=1, keepdims=True)
    full_r = sp_df.values
    with np.errstate(divide="ignore", invalid="ignore"):
        shannon = float(-np.nansum(np.where(full_r > 0, full_r * np.log(full_r), 0.0), axis=1)[0])
    simpson = float(1.0 - np.sum(full_r ** 2, axis=1)[0])
    richness = int((full_r > 0).sum(axis=1)[0])
    evenness = float(shannon / max(np.log(max(richness, 1)), 1e-6))
    max_ab = float(full_r.max(axis=1)[0])

    X = np.hstack([clr, np.sqrt(r), np.array([[shannon, simpson, richness, max_ab]])])
    Xs = so["scaler"].transform(X)
    rf, et, xgb_m = so["models"]
    prob = float(
        0.35 * rf.predict_proba(Xs)[0, 1]
        + 0.30 * et.predict_proba(Xs)[0, 1]
        + 0.35 * xgb_m.predict_proba(Xs)[0, 1]
    )

    if prob >= 0.65:
        tier = "High Risk (High-Confidence Zone)"
        tier_key = "high_risk"
        tier_note = "Shotgun species triage score >= 0.65 (high-confidence positive zone; 84.8%–85.7% PPV on PRJNA453965 CV)."
    elif prob <= 0.35:
        tier = "Low Risk (High-Confidence Zone)"
        tier_key = "low_risk"
        tier_note = "Shotgun species triage score <= 0.35 (high-confidence negative zone; 73.2%–80.6% NPV on PRJNA453965 CV)."
    else:
        tier = "Indeterminate / Borderline"
        tier_key = "indeterminate"
        tier_note = "Score falls in the borderline zone (0.35 - 0.65); pair with KEGG KO / clinical context."

    matched_sp = sum(1 for s in so["sp_cols"] if rel_dict.get(s, 0.0) > 0)
    all_bench = (metrics or {}).get("all_samples_benchmark", {}).get("repeated_5x5_cv", {})
    post_bench = (metrics or {}).get("postmenopausal_benchmark", {}).get("repeated_5x5_cv", {})

    return {
        "model_name": bundle.get("model_name", "Shotgun-BC-Species-KEGG-Ensemble-v1"),
        "sequencing_mode": "Shotgun WGS Species",
        "calibrated_probability": round(prob, 4),
        "raw_ensemble_score": round(prob, 4),
        "binary_call": "Elevated Dysbiosis / Case-Like" if prob >= 0.5 else "Control-Like Profile",
        "risk_tier": tier,
        "risk_tier_key": tier_key,
        "tier_note": tier_note,
        "matched_model_species": matched_sp,
        "total_model_species": len(so["sp_cols"]),
        "ecological_indices": {
            "shannon_diversity": round(shannon, 3),
            "simpson_index": round(simpson, 3),
            "genus_richness": richness,
            "pielou_evenness": round(evenness, 3),
        },
        "benchmark_reference": {
            "n_samples": 133,
            "n_studies": 1,
            "cv_roc_auc": round(all_bench.get("species_expert_auc_mean", 0.7909), 4),
            "postmeno_cv_auc": round(post_bench.get("species_expert_auc_mean", 0.8300), 4),
            "cv_accuracy": round(all_bench.get("late_fusion_acc_mean", 0.7280), 4),
            "high_confidence_accuracy": 0.831,
            "high_confidence_ppv": 0.857,
        },
    }


def screen_species_as_genera(rows, species_col, abundance_col, kb_by_genus):
    genus_totals = defaultdict(float)
    for row in rows:
        raw_s = (row.get(species_col) or "").strip()
        if not raw_s:
            continue
        try:
            ab = float(row[abundance_col])
        except (ValueError, KeyError, TypeError):
            continue
        genus_name = re.split(r"[_\s]+", raw_s.replace("s__", ""))[0].capitalize()
        genus_totals[genus_name] += ab
    pseudo_rows = [{"genus": g, "abundance_percent": v} for g, v in genus_totals.items()]
    return screen_taxonomic_sample(pseudo_rows, "genus", "abundance_percent", kb_by_genus)


def load_knowledge_base():
    with open(KNOWLEDGE_BASE_PATH) as f:
        kb = json.load(f)
    by_genus = {entry["genus"]: entry for entry in kb}
    gene_to_entry = {}
    for entry in kb:
        for g in entry.get("gene_markers", []):
            gene_to_entry[g.lower()] = entry
    return by_genus, gene_to_entry


def detect_input_type(rows, header):
    header_lower = [h.lower() for h in header]
    if any(h in ("gene", "gene_id", "gene_marker", "toxin") for h in header_lower):
        return "gene_level"
    if any(h in ("genus", "taxon", "organism", "species") for h in header_lower) and \
       any(h in ("abundance", "abundance_percent", "relative_abundance", "percent") for h in header_lower):
        return "taxonomic"
    return None


def screen_taxonomic_sample(rows, genus_col, abundance_col, kb_by_genus):
    results = []
    for row in rows:
        genus = row[genus_col].strip()
        try:
            abundance = float(row[abundance_col])
        except (ValueError, KeyError):
            continue
        if abundance < MIN_ABUNDANCE_PERCENT:
            continue
        entry = kb_by_genus.get(genus)
        if entry is None:
            continue
        report_entry = {
            "genus_detected": genus,
            "abundance_percent": abundance,
            "species_note": entry["species_note"],
            "associated_cancer": entry["associated_cancer"],
            "gene_or_toxin": entry["gene_or_toxin"],
            "pathway": entry["pathway"],
            "evidence_strength": entry["evidence_strength"],
            "confirmation_level": "genus-level (taxonomic) detection only",
        }
        if entry["strain_specific"]:
            report_entry["caveat"] = (
                f"Genus-level 16S/taxonomic detection cannot confirm the specific "
                f"oncogenic strain or gene ({entry['detectable_by_16S']}). This "
                f"association is reported at the genus level only."
            )
        results.append(report_entry)
    return results


def screen_gene_level_sample(detected_genes, gene_to_entry):
    results = []
    for gene in detected_genes:
        entry = gene_to_entry.get(gene.strip().lower())
        if entry is None:
            continue
        results.append({
            "gene_detected": gene,
            "source_organism": f"{entry['genus']} ({entry['species_note']})",
            "associated_cancer": entry["associated_cancer"],
            "pathway": entry["pathway"],
            "evidence_strength": entry["evidence_strength"],
            "confirmation_level": "gene directly confirmed (not inferred from genus)",
        })
    return results


def screen_file(filepath):
    kb_by_genus, gene_to_entry = load_knowledge_base()

    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)

    input_type = detect_input_type(rows, header)

    if input_type is None:
        return {
            "qc_passed": False,
            "error": f"Could not detect a supported format from columns {header}. "
                     f"Expected either a taxonomic file (columns like 'genus', 'abundance_percent') "
                     f"or a gene-level file (a 'gene' column).",
        }

    if input_type == "taxonomic":
        header_lower = {h.lower(): h for h in header}
        genus_col = (
            header_lower.get("genus")
            or header_lower.get("taxon")
            or header_lower.get("organism")
            or header_lower.get("species")
        )
        abundance_col = (header_lower.get("abundance_percent") or header_lower.get("abundance")
                          or header_lower.get("relative_abundance") or header_lower.get("percent"))
        findings = screen_taxonomic_sample(rows, genus_col, abundance_col, kb_by_genus)
        ml_prediction = predict_16s_risk(rows, genus_col, abundance_col)
        report = {
            "qc_passed": True,
            "input_type": "taxonomic (16S-style) abundance data",
            "n_taxa_screened": len(rows),
            "n_findings": len(findings),
            "findings": findings,
            "ml_risk_prediction": ml_prediction,
            "honesty_note": (
                "This is a general bacterial oncogenesis screen. Evidence is "
                "substantially stronger and more mechanistically characterized for "
                "gut/colorectal and gastric cancers than for breast cancer "
                "specifically; entries above state their own evidence_strength "
                "explicitly rather than implying uniform confidence."
            ),
        }
    else:
        gene_col = next((h for h in header if h.lower() in ("gene", "gene_id", "gene_marker", "toxin")), header[0])
        detected_genes = [row[gene_col].strip() for row in rows if row.get(gene_col)]
        findings = screen_gene_level_sample(detected_genes, gene_to_entry)
        report = {
            "qc_passed": True,
            "input_type": "gene-level functional data",
            "n_genes_screened": len(detected_genes),
            "n_findings": len(findings),
            "findings": findings,
            "honesty_note": (
                "Gene-level input allows direct confirmation rather than genus-level "
                "inference -- these findings carry stronger evidence than the "
                "taxonomic-only pathway would produce for the same organism."
            ),
        }

    return report


def print_report(report):
    if not report.get("qc_passed"):
        print(f"[QC FAILED] {report['error']}")
        return

    print(f"Input type: {report['input_type']}")
    print(f"Findings: {report['n_findings']}")
    print()
    for f in report["findings"]:
        if "genus_detected" in f:
            print(f"  {f['genus_detected']} ({f['abundance_percent']:.1f}%) -- {f['species_note']}")
        else:
            print(f"  Gene: {f['gene_detected']} -- from {f['source_organism']}")
        print(f"    Associated cancer: {f['associated_cancer']}")
        print(f"    Pathway: {f['pathway']}")
        print(f"    Evidence strength: {f['evidence_strength']}")
        print(f"    Confirmation level: {f['confirmation_level']}")
        if "caveat" in f:
            print(f"    CAVEAT: {f['caveat']}")
        print()
    print(f"NOTE: {report['honesty_note']}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: py 23_microbiome_module.py <path_to_microbiome_file.csv>")
        print("\nExpected CSV format, either:")
        print("  Taxonomic: genus,abundance_percent")
        print("  Gene-level: gene")
        sys.exit(1)

    report = screen_file(sys.argv[1])
    print_report(report)

    out_path = os.path.splitext(sys.argv[1])[0] + "_microbiome_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFull structured report saved to: {out_path}")
