"""Bridge between the web service and the pinned shotgun scorer."""

import json
from pathlib import Path
import sys

import joblib
import pandas as pd

from predict_fair_shotgun import predict, profile_frame


def main():
    model = joblib.load(Path(sys.argv[1]))
    request = json.load(sys.stdin)
    metrics = model["validation"]["mean_fold_metrics"]
    model_info = {
        "model_name": model["model_name"],
        "sequencing_mode": "Shotgun WGS species",
        "benchmark_reference": {
            "n_samples": 133,
            "validation_type": "Internal repeated cross-validation on Zhu",
            "cv_accuracy": metrics["accuracy"],
            "cv_roc_auc": metrics["roc_auc"],
            "sensitivity": metrics["sensitivity"],
            "specificity": metrics["specificity"],
        },
    }
    if request.get("check"):
        return model_info
    rows = pd.DataFrame(request["rows"], columns=["species", "abundance_percent"])
    try:
        matrix = profile_frame(rows, "upload")
        result = predict(model, matrix).iloc[0]
    except ValueError as error:
        return {"input_error": str(error)}
    return {
        **model_info,
        "model_score": float(result["model_score"]),
        "threshold": float(result["threshold"]),
        "matched_model_species": int(result["matched_model_species"]),
        "profile_label": "Case-like profile" if result["predicted_case"] else "Control-like profile",
    }


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
