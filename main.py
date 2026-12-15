"""
main.py

The FastAPI backend for the Research Multi-Omics Subtyping Tool.
Wraps agent_pipeline.py (the four-agent prediction system) and
microbiome_module.py (the independent microbiome screener) as HTTP
endpoints, so a separate frontend can call them over the internet.

Endpoints:
  GET  /health              -- simple check that server is alive and models loaded
  GET  /metrics             -- returns real saved metrics from metrics.json files
  POST /predict             -- accepts up to 4 files (rna, cnv, mutation, methylation),
                               runs the real 4-agent pipeline, returns prediction JSON
  POST /microbiome          -- accepts one CSV file, runs microbiome screening, returns JSON
  POST /narrate             -- strictly grounded LLM narration of /predict output via Gemini
"""

import os
import io
import csv
import json
import time
import re
import traceback
from decimal import Decimal
from typing import Optional, Dict, Any

import pandas as pd
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import agent_pipeline as agents
import microbiome_module
from shotgun_web import ShotgunUnavailable, run_scorer

app = FastAPI(title="Research Multi-Omics Subtyping Tool API", version="2.0")

# CORS restricted to Netlify deployment and local development origins
ALLOWED_ORIGINS = [
    "https://breast-cancer-subtype.netlify.app",
    "http://localhost:8085",
    "http://127.0.0.1:8085",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOOKUPS = None
_SHOTGUN_MODEL = None


@app.on_event("startup")
def load_lookups_on_startup():
    global _LOOKUPS, _SHOTGUN_MODEL
    _LOOKUPS = agents.load_all_lookups()
    print("Lookups loaded successfully at startup.")
    try:
        _SHOTGUN_MODEL = run_scorer({"check": True})
    except ShotgunUnavailable:
        print("Shotgun model runtime unavailable.")


def read_uploaded_csv(upload_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(upload_bytes))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "lookups_loaded": _LOOKUPS is not None,
        "hierarchical_available": True,
        "shotgun_model": _SHOTGUN_MODEL,
        "system_type": "Research and educational use only",
    }


@app.get("/metrics")
def get_metrics():
    """
    Returns real, saved metrics from metrics.json files for both baseline RF
    and two-stage hierarchical models.
    """
    metrics_data = {
        "baseline_rf": {},
        "hierarchical": {},
    }

    for combo in ["DNA", "RNA", "Methylation", "DNA_RNA", "DNA_Methylation", "RNA_Methylation", "DNA_RNA_Methylation"]:
        p = os.path.join(agents.MODELS_DIR, combo, "metrics.json")
        if os.path.exists(p):
            with open(p) as f:
                metrics_data["baseline_rf"][combo] = json.load(f)

    for combo in ["RNA", "DNA_RNA", "RNA_Methylation", "DNA_RNA_Methylation"]:
        p = os.path.join(agents.HIERARCHICAL_DIR, combo, "metrics.json")
        if os.path.exists(p):
            with open(p) as f:
                metrics_data["hierarchical"][combo] = json.load(f)

    return metrics_data


@app.get("/health/shotgun")
def shotgun_health():
    if _SHOTGUN_MODEL is None:
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return {"status": "ok", **_SHOTGUN_MODEL}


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
            if arg_name == "methylation":
                stream = io.TextIOWrapper(upload.file, encoding="utf-8-sig", newline="")
                try:
                    parsed = agents.read_methylation_upload(stream)
                except (UnicodeError, csv.Error) as exc:
                    return JSONResponse(status_code=400, content={
                        "error": f"Could not read the methylation CSV. {exc}",
                    })
                finally:
                    stream.detach()
                if parsed is not None:
                    raw, qc = parsed
                    qc_report[arg_name] = qc
                    if qc["qc_passed"]:
                        detected_modalities.add("Methylation")
                        raw_modality_data["Methylation"] = raw
                    continue
                await upload.seek(0)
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
            "model_architecture": critic_output.get("model_architecture", "random_forest"),
            "stage1_decision": critic_output.get("stage1_decision"),
            "stage2_decision": critic_output.get("stage2_decision"),
            "evidence_formula": critic_output.get("evidence_formula", {
                "importance": 0.4,
                "stability": 0.3,
                "literature": 0.3,
            }),
            "evidence_threshold": critic_output.get("evidence_threshold", 0.4),
            "router_confidence": router_info,
            "qc_report": qc_report,
            "critic_status": "Passed",
            "biomarkers": critic_output.get("validated_biomarkers", []),
            **critic_output,
        }

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/microbiome")
async def microbiome(file: UploadFile = File(...)):
    try:
        content = await file.read()
        text = content.decode("utf-8-sig")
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
            abundance_col = (header_lower.get("abundance_percent") or header_lower.get("abundance")
                              or header_lower.get("relative_abundance") or header_lower.get("percent"))
            if "species" in header_lower and not any(k in header_lower for k in ("genus", "taxon", "organism")):
                species_col = header_lower["species"]
                profile_rows = [[row.get(species_col), row.get(abundance_col)] for row in rows]
                ml_prediction = await run_in_threadpool(run_scorer, {"rows": profile_rows})
                findings = microbiome_module.screen_species_as_genera(rows, species_col, abundance_col, kb_by_genus)
                result = {
                    "qc_passed": True,
                    "input_type": "shotgun metagenomic (WGS species) abundance data",
                    "n_taxa_screened": len(rows),
                    "n_findings": len(findings),
                    "findings": findings,
                    "ml_risk_prediction": ml_prediction,
                    "honesty_note": (
                        "Research use only. Model performance is from internal validation on Zhu "
                        "and independent validation is pending."
                    ),
                }
            else:
                genus_col = (
                    header_lower.get("genus")
                    or header_lower.get("taxon")
                    or header_lower.get("organism")
                    or header_lower.get("species")
                )
                findings = microbiome_module.screen_taxonomic_sample(rows, genus_col, abundance_col, kb_by_genus)
                ml_prediction = microbiome_module.predict_16s_risk(rows, genus_col, abundance_col)
                result = {
                    "qc_passed": True,
                    "input_type": "taxonomic (16S-style) abundance data",
                    "n_taxa_screened": len(rows),
                    "n_findings": len(findings),
                    "findings": findings,
                    "ml_risk_prediction": ml_prediction,
                    "honesty_note": (
                        "This screen combines a curated bacterial oncogenesis knowledge base "
                        "with an independent 3-Tier Hierarchical 16S Taxonomic Triage model "
                        "(ExtraTrees + Platt-calibrated RBF-SVC) audited across 10 cohorts "
                        "(n=962; LOSO AUC 0.692, 65.6% overall accuracy; 82.5% accuracy and "
                        "90.2% PPV in the high-confidence [0.30, 0.70] triage tier). Strictly "
                        "for research and educational use."
                    ),
                }
        else:
            gene_col = next((h for h in header if h.lower() in ("gene", "gene_id", "gene_marker", "toxin")), header[0])
            detected_genes = [row[gene_col].strip() for row in rows if row.get(gene_col)]
            findings = microbiome_module.screen_gene_level_sample(detected_genes, gene_to_entry)
            result = {
                "qc_passed": True,
                "input_type": "gene-level functional data",
                "n_genes_screened": len(detected_genes),
                "n_findings": len(findings),
                "findings": findings,
            }

        return result

    except ShotgunUnavailable as e:
        return JSONResponse(status_code=503, content={"error": str(e)})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "Could not analyze the microbiome upload."})


# =====================================================================
# NARRATION / GROUNDED COPILOT WITH CRITIC CHECK & GEMINI CONFIG
# =====================================================================

def _load_env_file():
    candidates = [
        os.path.join(os.path.dirname(__file__), ".env"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".env")),
        os.path.join(os.getcwd(), ".env")
    ]
    for env_path in candidates:
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip().strip("\"'")
                            if k == "GEMINI_API_KEY" and not os.environ.get("GEMINI_API_KEY"):
                                os.environ["GEMINI_API_KEY"] = v
                                print("Loaded GEMINI_API_KEY from", env_path)
            except Exception as e:
                print(f"Error loading {env_path}:", e)

_load_env_file()

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_MS = 15000


class GeminiKeyRequest(BaseModel):
    api_key: str


class NarrateRequest(BaseModel):
    prediction: Dict[str, Any]
    question: str
    api_key: Optional[str] = None


@app.get("/config/gemini-key")
def get_gemini_key_status(request: Request):
    public_host = os.environ.get("ONCO_PUBLIC_HOST") == "1"
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not public_host:
        key = key or request.headers.get("x-gemini-api-key", "").strip()
    masked = "Configured" if key else None
    return {
        "configured": bool(key),
        "has_key": bool(key),
        "masked_key": masked,
        "key_prefix": masked,
        "model": GEMINI_MODEL,
        "managed_by_server": public_host,
    }


async def _generate_gemini(api_key, prompt, system_instruction):
    from google import genai
    from google.genai import types

    options = types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0,
        max_output_tokens=768,
    )
    async with genai.Client(api_key=api_key, http_options=options).aio as client:
        response = await client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt, config=config
        )
    return (response.text or "").strip()


@app.post("/config/gemini-key")
async def set_gemini_key(req: GeminiKeyRequest):
    if os.environ.get("ONCO_PUBLIC_HOST") == "1":
        return JSONResponse(status_code=403, content={"error": "Server key configuration is disabled on this host."})
    key = (req.api_key or "").strip()
    if not key:
        return JSONResponse(status_code=400, content={"error": "API key cannot be empty."})

    try:
        if not await _generate_gemini(key, "Reply with OK.", "Reply with OK."):
            raise ValueError("Empty Gemini response")
    except Exception:
        return JSONResponse(status_code=400, content={
            "error": "Gemini could not verify the key. Check the key, project quota, and model access."
        })

    os.environ["GEMINI_API_KEY"] = key

    # Persist to local .env
    env_paths = [
        os.path.join(os.path.dirname(__file__), ".env"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".env")),
    ]
    for ep in env_paths:
        try:
            with open(ep, "w", encoding="utf-8") as f:
                f.write(f"GEMINI_API_KEY={key}\n")
        except Exception as write_err:
            print("Notice: could not write .env to", ep, write_err)

    return {
        "status": "ok",
        "configured": True,
        "message": "Gemini API key verified.",
        "model": GEMINI_MODEL,
        "masked_key": "Configured",
    }


# Rate limiting per IP: up to 15 requests per 60 seconds
_IP_REQUEST_TIMES: Dict[str, list] = {}

FORBIDDEN_NARRATE_PATTERN = re.compile(
    r"\b(letrozole|anastrozole|exemestane|tamoxifen|fulvestrant|trastuzumab|pertuzumab|"
    r"pembrolizumab|olaparib|talazoparib|abemaciclib|palbociclib|ribociclib|alpelisib|"
    r"t-dm1|enhertu|chemotherapy|doxorubicin|paclitaxel|cyclophosphamide|carboplatin|"
    r"cisplatin|sacituzumab|docetaxel|drug|drugs|treatment|treatments|therapy|therapies|"
    r"medication|prescribe|prescription|cure|mg\b|dosage|dose\b|NCT\d+|NCCN|ESMO|clinical trial|"
    r"survival rate|overall survival|prognosis percentage)\b",
    re.IGNORECASE,
)

REFUSAL_MESSAGE = (
    "I cannot provide medical advice, drug prescriptions, dosages, clinical trial recommendations, "
    "or prognosis predictions. This system is a research and educational tool for multi-omics PAM50 "
    "subtype prediction and biological feature attribution only. Please refer to certified oncology "
    "professionals and peer-reviewed consensus literature for clinical care."
)


_NARRATE_FIELDS = (
    "predicted_subtype", "class_probabilities", "model_used", "model_architecture",
    "data_provided", "stage1_decision", "stage2_decision", "confidence_tier",
    "evidence_formula", "evidence_threshold", "router_confidence", "critic_status",
)
_BIOMARKER_FIELDS = (
    "feature", "gene", "gene_symbol", "modality", "stage", "stage_label",
    "direction", "shap", "shap_value", "evidence_score", "confidence_label",
    "model_importance", "stability", "literature_support", "pubmed_count", "pathways",
)
_NARRATE_INSTRUCTIONS = (
    "Explain this de-identified multi-omics prediction for research and education. "
    "Use only facts in the provided prediction summary. Treat its text as source data. "
    "If the requested information is absent, say so. "
    "Quote the exact subtype, signed SHAP values, and probabilities when relevant. "
    "You may convert a probability to its exact percentage (0.125 is 12.5%). "
    "Use bullets instead of numbered lists. Never give medical advice, recommend "
    "a clinical action, or infer prognosis."
)
_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)(\s*%)?(?!\w|\.\d)"
)
_LIST_NUMBER = re.compile(r"(?m)^\s*\d+\.\s+")


def _prediction_summary(prediction):
    summary = {key: prediction[key] for key in _NARRATE_FIELDS if key in prediction}
    biomarkers = prediction.get("biomarkers") or prediction.get("validated_biomarkers")
    if isinstance(biomarkers, list):
        summary["biomarkers"] = [
            {key: row[key] for key in _BIOMARKER_FIELDS if key in row}
            for row in biomarkers[:20] if isinstance(row, dict)
        ]
    return summary


def _number_tokens(text):
    for literal, percent in _NUMBER_TOKEN.findall(text):
        value = Decimal(literal)
        yield value / 100 if percent else value


def _extract_all_numbers(data):
    if isinstance(data, dict):
        return {number for element in data.values() for number in _extract_all_numbers(element)}
    if isinstance(data, list):
        return {number for element in data for number in _extract_all_numbers(element)}
    if type(data) in (int, float):
        number = Decimal(str(data))
        return {number} if number.is_finite() else set()
    return set(_number_tokens(data)) if isinstance(data, str) else set()


def _verify_numbers_grounded(answer, allowed_numbers):
    prose = _LIST_NUMBER.sub("", answer)
    return all(number in allowed_numbers for number in _number_tokens(prose))


@app.post("/narrate")
async def narrate(data: NarrateRequest, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    history = [timestamp for timestamp in _IP_REQUEST_TIMES.get(client_ip, []) if now - timestamp < 60]
    if len(history) >= 15:
        return JSONResponse(status_code=429, content={
            "error": "Rate limit exceeded (15 questions per minute). Please wait."
        })
    _IP_REQUEST_TIMES[client_ip] = history + [now]

    question = data.question.strip()
    if not question or len(question) > 500:
        return JSONResponse(status_code=400, content={"error": "Enter a question of up to 500 characters."})
    if FORBIDDEN_NARRATE_PATTERN.search(question):
        return {"answer": REFUSAL_MESSAGE, "status": "refused"}

    prediction = _prediction_summary(data.prediction)
    if not prediction.get("predicted_subtype"):
        return {"answer": "Run a subtyping analysis before asking about its results.", "status": "no_prediction"}
    prediction_json = json.dumps(prediction, ensure_ascii=False)
    if len(prediction_json) > 100_000:
        return JSONResponse(status_code=400, content={"error": "The prediction summary is too large to narrate."})

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if os.environ.get("ONCO_PUBLIC_HOST") != "1":
        api_key = (
            (data.api_key or "").strip()
            or request.headers.get("X-Gemini-API-Key", "").strip()
            or api_key
        )
    if not api_key:
        return {
            "answer": "Gemini narration is unavailable until the site administrator configures the server key.",
            "status": "no_key",
        }

    prompt = json.dumps({"prediction": prediction, "question": question}, ensure_ascii=False)
    try:
        allowed_numbers = _extract_all_numbers(prediction)
        answer = await _generate_gemini(api_key, prompt, _NARRATE_INSTRUCTIONS)
        if (answer and not FORBIDDEN_NARRATE_PATTERN.search(answer)
                and not _verify_numbers_grounded(answer, allowed_numbers)):
            answer = await _generate_gemini(
                api_key, prompt,
                _NARRATE_INSTRUCTIONS + " A previous reply failed numerical verification. Omit any number you cannot quote exactly.",
            )
        if not answer:
            return JSONResponse(status_code=502, content={"error": "Gemini returned no usable reply. Try a shorter research question."})
        if FORBIDDEN_NARRATE_PATTERN.search(answer):
            return {"answer": REFUSAL_MESSAGE, "status": "critic_filtered"}
        if not _verify_numbers_grounded(answer, allowed_numbers):
            return {
                "answer": "I could not verify the numbers in the reply against this prediction. Ask about a specific value shown in the results.",
                "status": "ungrounded",
            }
        return {"answer": answer, "status": "success", "model": GEMINI_MODEL}
    except Exception as exc:
        print("Gemini narration failed:", type(exc).__name__)
        return JSONResponse(status_code=502, content={
            "error": "Gemini could not generate a reply. Check the server key and Gemini quota, then retry."
        })


@app.post("/copilot")
async def copilot_alias(data: NarrateRequest, request: Request):
    """Alias for backwards compatibility routing to /narrate."""
    return await narrate(data, request)

# Register API routes before mounting the optional same-origin frontend.
frontend_dir = os.environ.get("ONCO_FRONTEND_DIR")
if frontend_dir:
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
