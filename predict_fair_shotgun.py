"""Score an HGMT bacterial TSV or a single sample's species-abundance CSV."""

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def normalized_species(value):
    name = str(value).strip()
    if "s__" in name:
        name = name.rsplit("s__", 1)[-1]
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def profile(path):
    name = path.name.casefold()
    data = pd.read_csv(path, sep="\t" if name.endswith((".tsv", ".tsv.gz")) else ",")
    return profile_frame(data, path.stem)


def profile_frame(data, sample_name):
    if {"run_accession", "taxa", "hgmt_relative_abundance"}.issubset(data.columns):
        data = data[data["taxa"].str.rsplit("|", n=1).str[-1].str.startswith("s__", na=False)]
        data = data.rename(columns={"taxa": "species", "hgmt_relative_abundance": "abundance_percent"})
    else:
        required = {"species", "abundance_percent"}
        if not required.issubset(data.columns):
            raise ValueError("Expected HGMT TSV columns or species and abundance_percent CSV columns")
        if "run_accession" not in data.columns:
            data = data.assign(run_accession=sample_name)
    names_with_ranks = data["species"].astype("string")
    is_lineage = names_with_ranks.str.contains("|", regex=False, na=False)
    at_species_rank = names_with_ranks.str.rsplit("|", n=1).str[-1].str.startswith("s__", na=False)
    data = data[~is_lineage | at_species_rank]
    names = data["species"].astype("string").fillna("").map(normalized_species)
    abundance = pd.to_numeric(data["abundance_percent"], errors="raise")
    if data.empty or names.eq("").any() or data["run_accession"].isna().any():
        raise ValueError("Expected a nonempty profile with species and sample IDs")
    if not np.isfinite(abundance).all() or abundance.lt(0).any():
        raise ValueError("Abundances must be finite and nonnegative")
    matrix = data.assign(species=names, abundance=abundance).pivot_table(
        index="run_accession", columns="species", values="abundance", fill_value=0, aggfunc="sum"
    )
    total = matrix.sum(axis=1)
    if total.le(0).any():
        raise ValueError("Every sample requires positive total abundance")
    return matrix.div(total, axis=0)


def predict(bundle, matrix):
    lookup = bundle["species_only"]
    restricted = matrix.reindex(columns=lookup["sp_cols"], fill_value=0).to_numpy()
    matches = (restricted > 0).sum(axis=1)
    if (matches == 0).any():
        raise ValueError("Every sample must contain at least one species used by the model")
    transformed = np.log(restricted + 1e-5)
    transformed -= transformed.mean(axis=1, keepdims=True)
    full = matrix.to_numpy()
    log_full = np.zeros_like(full)
    np.log(full, where=full > 0, out=log_full)
    diversity = [-(full * log_full).sum(axis=1), 1 - (full ** 2).sum(axis=1), (full > 0).sum(axis=1), full.max(axis=1)]
    x = lookup["scaler"].transform(np.column_stack([transformed, np.sqrt(restricted), *diversity]))
    score = sum(weight * model.predict_proba(x)[:, 1] for weight, model in zip((0.35, 0.30, 0.35), lookup["models"]))
    threshold = bundle["classification_threshold"]
    return pd.DataFrame({"run_accession": matrix.index, "model_score": score, "matched_model_species": matches,
                         "threshold": threshold, "predicted_case": (score >= threshold).astype(int)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Local verified fair_shotgun_species.joblib")
    parser.add_argument("profile", type=Path, help="Processed input with species and abundance values")
    args = parser.parse_args()
    print(predict(joblib.load(args.bundle), profile(args.profile)).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
