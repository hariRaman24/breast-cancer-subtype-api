"""Run the verified shotgun predictor in its own Python environment."""

import json
import os
from pathlib import Path
import subprocess
import sys


BACKEND_DIR = Path(__file__).resolve().parent
MODEL_PATH = BACKEND_DIR / "model_data" / "microbiome_shotgun" / "fair_shotgun_species.joblib"


class ShotgunUnavailable(RuntimeError):
    """The model runtime could not produce a valid response."""


def run_scorer(payload):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    module_path = environment.pop("ONCO_SHOTGUN_PYTHONPATH", None)
    if module_path:
        environment["PYTHONPATH"] = module_path
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    executable = os.environ.get("ONCO_SHOTGUN_PYTHON", sys.executable)
    command = [executable, "-B", str(BACKEND_DIR / "shotgun_worker.py"), str(MODEL_PATH)]
    options = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        invocation = subprocess.run(command, input=json.dumps(payload), capture_output=True,
                                    encoding="utf-8", env=environment, timeout=40, **options)
        if invocation.returncode != 0:
            raise ShotgunUnavailable("Shotgun model runtime is unavailable.")
        response = json.loads(invocation.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise ShotgunUnavailable("Shotgun model runtime is unavailable.") from exc
    if "input_error" in response:
        raise ValueError(response["input_error"])
    return response
