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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_BASE_PATH = os.path.join(SCRIPT_DIR, "microbiome_knowledge_base.json")

MIN_ABUNDANCE_PERCENT = 1.0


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
        genus_col = header_lower.get("genus") or header_lower.get("taxon") or header_lower.get("organism")
        abundance_col = (header_lower.get("abundance_percent") or header_lower.get("abundance")
                          or header_lower.get("relative_abundance") or header_lower.get("percent"))
        findings = screen_taxonomic_sample(rows, genus_col, abundance_col, kb_by_genus)
        report = {
            "qc_passed": True,
            "input_type": "taxonomic (16S-style) abundance data",
            "n_taxa_screened": len(rows),
            "n_findings": len(findings),
            "findings": findings,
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
