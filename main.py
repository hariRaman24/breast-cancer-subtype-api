"""
main.py

The FastAPI backend for the breast cancer subtype prediction system.
Wraps agent_pipeline.py (the four-agent prediction system) and
microbiome_module.py (the independent microbiome screener) as HTTP
endpoints, so a separate frontend can call them over the internet.

Endpoints:
  GET  /health              -- simple check that the server is alive and
                                model files loaded correctly
  POST /predict              -- accepts up to 4 files (rna, cnv, mutation,
                                methylation), runs the full agent pipeline,
                                returns the validated prediction as JSON
  POST /microbiome           -- accepts one CSV file, runs the microbiome
                                screening module, returns JSON

CORS is deliberately open (allow all origins) -- appropriate for a
student/research demo where the frontend's exact deployed URL isn't known
in advance, NOT a general production security practice.
"""

import io
import csv
import traceback

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import agent_pipeline as agents
import microbiome_module

app = FastAPI(title="Breast Cancer Subtype Prediction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOOKUPS = None


@app.on_event("startup")
def load_lookups_on_startup():
    global _LOOKUPS
    _LOOKUPS = agents.load_all_lookups()
    print("Lookups loaded successfully at startup.")


def read_uploaded_csv(upload_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(upload_bytes))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "lookups_loaded": _LOOKUPS is not None,
    }


@app.post("/predict")
async def predict(
    rna: UploadFile = File(None),
    cnv: UploadFile = File(None),
    mutation: UploadFile = File(None),
    methylation: UploadFile = File(None),
    patient_label: str = Form("uploaded_patient"),
):
    try:
        detected_modalities = set()
        raw_modality_data = {}
        qc_report = {}

        file_map = {"rna": rna, "cnv": cnv, "mutation": mutation, "methylation": methylation}
        for arg_name, upload in file_map.items():
            if upload is None:
                continue
            content = await upload.read()

            if arg_name == "mutation":
                df = read_uploaded_csv(content)
                gene_col = "Hugo_Symbol" if "Hugo_Symbol" in df.columns else df.columns[0]
                mutated_genes = df[gene_col].dropna().unique().tolist()
                modality, qc = agents.data_agent_detect_modality(df)
                qc_report[arg_name] = qc
                if qc["qc_passed"]:
                    detected_modalities.add(modality)
                    raw_modality_data["Mutation"] = {"mutated_genes": mutated_genes}
            else:
                df = read_uploaded_csv(content)
                if len(df) != 1:
                    df = df.iloc[[0]]
                raw_dict = df.iloc[0].to_dict()
                modality, qc = agents.data_agent_detect_modality(df)
                qc_report[arg_name] = qc
                if qc["qc_passed"]:
                    detected_modalities.add(modality)
                    raw_modality_data[modality] = raw_dict

        qc_failed = any(not q["qc_passed"] for q in qc_report.values())
        if qc_failed or not detected_modalities:
            return JSONResponse(status_code=400, content={
                "error": "QC failed or no valid files provided.",
                "qc_report": qc_report,
            })

        combo_name, router_info = agents.router_agent_select_combination(detected_modalities)
        if combo_name is None:
            return JSONResponse(status_code=400, content={"error": router_info["error"]})

        patient_features = agents.preprocess_new_patient(raw_modality_data, combo_name)
        reasoning_output = agents.reasoning_evidence_agent(combo_name, patient_features, _LOOKUPS)
        critic_output = agents.critic_agent_validate(reasoning_output)

        return {
            "patient_label": patient_label,
            "data_provided": sorted(detected_modalities),
            "model_used": combo_name,
            "router_confidence": router_info,
            **critic_output,
        }

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/microbiome")
async def microbiome(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = content.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        header = reader.fieldnames
        rows = list(reader)

        kb_by_genus, gene_to_entry = microbiome_module.load_knowledge_base()
        input_type = microbiome_module.detect_input_type(rows, header)

        if input_type is None:
            return JSONResponse(status_code=400, content={
                "error": f"Could not detect a supported format from columns {header}."
            })

        if input_type == "taxonomic":
            header_lower = {h.lower(): h for h in header}
            genus_col = header_lower.get("genus") or header_lower.get("taxon") or header_lower.get("organism")
            abundance_col = (header_lower.get("abundance_percent") or header_lower.get("abundance")
                              or header_lower.get("relative_abundance") or header_lower.get("percent"))
            findings = microbiome_module.screen_taxonomic_sample(rows, genus_col, abundance_col, kb_by_genus)
            result = {
                "qc_passed": True, "input_type": "taxonomic (16S-style) abundance data",
                "n_taxa_screened": len(rows), "n_findings": len(findings), "findings": findings,
            }
        else:
            gene_col = next((h for h in header if h.lower() in ("gene", "gene_id", "gene_marker", "toxin")), header[0])
            detected_genes = [row[gene_col].strip() for row in rows if row.get(gene_col)]
            findings = microbiome_module.screen_gene_level_sample(detected_genes, gene_to_entry)
            result = {
                "qc_passed": True, "input_type": "gene-level functional data",
                "n_genes_screened": len(detected_genes), "n_findings": len(findings), "findings": findings,
            }

        return result

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})
