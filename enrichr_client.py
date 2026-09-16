"""
26_enrichr_client.py

Live pathway enrichment via Enrichr (https://maayanlab.cloud/Enrichr),
a free, widely-used bioinformatics enrichment tool. This replaces
"is this gene in my hand-picked list of 13 pathways?" with a genuine
statistical test: "given these N genes together, which pathways/GO terms
are they significantly over-represented in, compared to chance?" --
checked against Enrichr's full KEGG, GO Biological Process, and Reactome
databases (thousands of pathways), not a small curated subset.

HOW THIS DIFFERS FROM THE CURATED-LIST APPROACH:
  - The curated list (cancer_pathway_genes.csv) checks EACH gene
    individually against ~1,469 pre-selected genes across 13 pathways.
  - This checks the WHOLE set of top genes TOGETHER against Enrichr's
    full pathway databases, using a proper enrichment statistic (Fisher's
    exact test, via Enrichr), and only reports pathways that are
    genuinely, statistically significantly enriched (adjusted p < 0.05),
    not just "this gene happens to be a member."
  - This can find real pathway connections the curated list simply never
    had a chance to include, since it isn't limited to 13 pre-chosen
    pathways.

FAILURE HANDLING: if the live API call fails for any reason (no internet,
Enrichr temporarily down, API format change), this returns an empty
result with a clear reason -- it NEVER raises an exception that would
break the calling prediction pipeline. The curated-list lookup remains
in place as an always-available fallback.

CACHING: results are cached locally (keyed by the exact sorted gene set)
so repeated runs on the same biomarker set don't re-query the API.

Requires: requests (pip install requests if not already available)
"""

import os
import json

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

ENRICHR_ADD_LIST_URL = "https://maayanlab.cloud/Enrichr/addList"
ENRICHR_ENRICH_URL = "https://maayanlab.cloud/Enrichr/enrich"
LIBRARIES = ["KEGG_2021_Human", "GO_Biological_Process_2021", "Reactome_2022"]
SIGNIFICANCE_THRESHOLD = 0.05
REQUEST_TIMEOUT_SECONDS = 20

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_data")
CACHE_PATH = os.path.join(DATA_DIR, "enrichr_cache.json")


def _load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}


def _save_cache(cache):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def _cache_key(gene_symbols):
    return "|".join(sorted(set(g.upper() for g in gene_symbols)))


def get_live_enrichment(gene_symbols, use_cache=True):
    """
    gene_symbols: list of gene symbols (e.g. ["TTK", "AURKA", "SKA1", ...])
        -- should be REAL gene symbols, not Ensembl IDs or CpG probe IDs.

    Returns: (gene_to_pathways: dict, error: str or None)
        gene_to_pathways maps each input gene -> list of significantly
        enriched pathway/term names it participates in (empty list if none).
        error is None on success, or a short string explaining why the
        live lookup didn't run (caller should fall back to the curated
        list lookup in that case, not treat this as fatal).
    """
    gene_symbols = [g for g in gene_symbols if g and isinstance(g, str)]
    if not gene_symbols:
        return {}, "No valid gene symbols provided."

    cache = _load_cache() if use_cache else {}
    key = _cache_key(gene_symbols)
    if use_cache and key in cache:
        return cache[key], None

    if not REQUESTS_AVAILABLE:
        return {g: [] for g in gene_symbols}, (
            "The 'requests' package is not installed -- run: pip install requests")

    gene_to_pathways = {g: [] for g in gene_symbols}
    genes_str = "\n".join(gene_symbols)

    try:
        response = requests.post(
            ENRICHR_ADD_LIST_URL,
            files={"list": (None, genes_str), "description": (None, "biomarker_set")},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        user_list_id = response.json()["userListId"]
    except Exception as e:
        return gene_to_pathways, f"Enrichr gene-list submission failed: {e}"

    any_library_succeeded = False
    for library in LIBRARIES:
        try:
            resp = requests.get(
                ENRICHR_ENRICH_URL,
                params={"userListId": user_list_id, "backgroundType": library},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            results = resp.json().get(library, [])
            any_library_succeeded = True
        except Exception as e:
            print(f"    (Enrichr library '{library}' failed: {e} -- continuing with other libraries)")
            continue

        for row in results:
            if len(row) < 7:
                continue
            term_name = row[1]
            overlapping_genes = row[5]
            adjusted_p = row[6]
            if adjusted_p < SIGNIFICANCE_THRESHOLD:
                for g in overlapping_genes:
                    g_upper = g.upper()
                    for input_gene in gene_symbols:
                        if input_gene.upper() == g_upper:
                            gene_to_pathways[input_gene].append(
                                f"{term_name} [{library}, adj-p={adjusted_p:.4f}]")

    if not any_library_succeeded:
        return gene_to_pathways, "All Enrichr library queries failed -- check internet connection."

    cache[key] = gene_to_pathways
    _save_cache(cache)
    return gene_to_pathways, None


if __name__ == "__main__":
    test_genes = ["TP53", "BRCA1", "ESR1", "ERBB2", "MYC"]
    print(f"Testing live Enrichr lookup with: {test_genes}")
    results, error = get_live_enrichment(test_genes, use_cache=False)
    if error:
        print(f"ERROR: {error}")
    else:
        for gene, pathways in results.items():
            print(f"\n{gene}: {len(pathways)} significant pathway(s)")
            for p in pathways[:3]:
                print(f"  - {p}")
