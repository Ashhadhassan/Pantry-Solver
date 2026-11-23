# Explainable Session-Based Pantry Constraint Solver

## Project Report and Proposal Compliance Review

**Prepared:** 23 November 2026  
**Version:** 2.0 (rebuilt on the full Food.com dataset)

## Executive Summary

The Explainable Session-Based Pantry Constraint Solver is implemented end to end and now runs on the **full Food.com dataset: 227,482 recipes (after cleaning 231,637 raw), 12,380 canonical ingredients and 1,132,367 interactions**. It uses a React/TypeScript frontend, a FastAPI backend, an inverted ingredient index, deterministic set-theoretic and IDF scoring, three baselines, hard constraint pruning, itemized ledgers and an offline evaluation harness.

Two findings should be read before the numbers. (1) The first full-scale run showed the proposed solver heavily biased toward tiny recipes (2-4 ingredients that are trivially "100% covered"), which gave it the worst held-out recovery of the three similarity methods (Hit@10 36%). An additive smoothing prior and an IDF-weighted Jaccard term fixed most of this (Hit@10 71%). (2) Even after the fix, **TF-IDF cosine is still clearly better at recovering the held-out recipe**; the proposed solver wins only on the "few missing ingredients" metric. Both results are reported as measured.

## Project Team

| Member | Roll Number | Primary Responsibility |
|---|---:|---|
| Syed Ashhad Hassan | Data Engineering & Inverted Indexing |
| Saad Shakeel | Core Solver, Baselines & Offline Evaluation |
| Muhammad Bilal | FastAPI Backend & Explanation Engine |
| Meeran Uz Zaman | React/TypeScript Frontend UI & UX |

## Proposal Compliance

| Proposal Requirement | Status | Evidence |
|---|---|---|
| Food.com dataset integration | Implemented | Full RAW_recipes.csv and RAW_interactions.csv processed: 227,482 recipes, 12,380-term vocabulary. |
| Session-based pantry matching | Implemented | Pantry names resolve to canonical IDs; candidates come from an inverted-index union. |
| Pantry coverage score | Implemented | Coverage = abs(P intersect R) / abs(R). |
| Jaccard similarity | Implemented | Jaccard = abs(P intersect R) / abs(P union R). |
| IDF missing-item penalty | Implemented | IDF-weighted retention of the recipe, i.e. 1 minus the IDF-weighted missing share. |
| Hard constraints | Implemented, partly | Max time, max calories, min protein PDV and six allergen exclusions. Fat, sugar, sodium and carb limits are not exposed, though the data is stored. |
| TF-IDF cosine baseline | Implemented | Ingredient-level TF-IDF vector space model (each canonical ingredient is one term). |
| Unweighted Jaccard baseline | Implemented | Selectable in API and frontend. |
| Popularity baseline | Implemented | Bayesian average of real ratings (zero-star "no rating" rows excluded). |
| Ledger explanations | Implemented | Matched and missing items, rarity tiers (occurrence-weighted IDF terciles), score penalties, constraint checks. |
| What-if simulation | Implemented | Frontend recalculates as missing items are marked purchased. |
| Offline evaluation harness | Implemented | Temporal leave-one-out on real user histories: Hit@5, Hit@10, MRR, MMIC@5/10, CVR. |
| 1,000-session benchmark | Implemented | 992 valid sessions (8 rejected for having under 3 target ingredients); `artifacts/evaluation_report.json`. |
| Evaluation dashboard | Implemented | Frontend compares all four algorithms; checked in a browser against the new report. |
| Latency target (under 50 ms) | Met in-process | 1,000 queries: mean 24 ms, p95 40 ms for the proposed solver (`artifacts/latency_report.json`). Excludes HTTP overhead. |
| Docker deployment | Written, not run | `docker-compose.yml` and Dockerfiles exist; Docker is not installed on the build machine. |

## System Architecture

The system is organized as a decoupled monorepo:

- React/TypeScript provides pantry selection, constraints, solver tuning, recipes, ledgers, and benchmark views.
- FastAPI provides health, autocomplete, recommendation, and evaluation endpoints.
- Precomputed pickle, Parquet and JSON artifacts support fast in-memory matching and scoring.
- Docker Compose provides orchestration for backend and frontend services.

The scoring flow is:

1. Resolve pantry strings to canonical ingredient IDs.
2. Generate candidate recipes through the inverted index union.
3. Prune candidates using time, calorie, protein, and allergen constraints.
4. Rank candidates (sparse-matrix scoring) with the proposed solver or a baseline.
5. Generate deterministic matched/missing ingredient ledgers and constraint checks for the top results.

## Evaluation Methodology

Temporal leave-one-out on real interactions (`backend/scripts/run_evaluation.py`, seed 42):

1. Take users with at least 4 liked recipes (rating 4 or more) in the corpus (25,069 users); sample sessions from them.
2. Hold out each user's **most recent** liked recipe as the target.
3. Session pantry = ingredients of the user's 2 previous liked recipes plus a random 70% or 85% of the target's ingredients.
4. Constraints are derived from the target so it is always feasible: max time and calories; for half the sessions also a minimum protein and 1-2 allergen exclusions the target does not contain.
5. Each algorithm ranks all feasible candidates (mean 54,379 per session). Hit@K and MRR use the full ranking.
6. CVR re-checks every top-10 recommendation against all constraints independently of the pruning code.

**What this protocol measures:** whether a method recovers the recipe the user actually cooked next, given that the pantry already holds most of its ingredients. It rewards similarity to one specific recipe. It does not directly reward "cook something with the fewest missing items", which is what the proposed solver optimises. MMIC measures that second goal.

## Benchmark (992 sessions, 227,482 recipes)

| Algorithm | Hit@5 | Hit@10 | MRR | MMIC@5 | MMIC@10 | CVR |
|---|---:|---:|---:|---:|---:|---:|
| Proposed IDF Solver (0.35 / 0.15 / 0.50, smoothing 3, IDF-weighted Jaccard) | 62.7% | 70.8% | 0.443 | 0.88 | 1.09 | 100% |
| TF-IDF Cosine | 77.7% | 84.6% | 0.599 | 1.91 | 2.30 | 100% |
| Unweighted Jaccard | 56.0% | 63.7% | 0.446 | 2.95 | 3.36 | 100% |
| Popularity | 0.8% | 0.9% | 0.006 | 7.05 | 6.77 | 100% |

MMIC = mean missing ingredients per recommended recipe (lower is better). CVR is 100% by construction of the pruning engine; it verifies constraint correctness and says nothing about ranking quality.

### Small-recipe bias and its fix

Before the fix (unsmoothed score), the proposed solver scored Hit@5 24.8%, Hit@10 36.1%, MRR 0.184, MMIC@5 0.22. A fully covered 2-ingredient recipe scores near 100%, so tiny recipes (for example a 2-ingredient garlic oil, a 4-ingredient onion salad) filled the top ranks.

The fix is additive smoothing with lambda = 3 pseudo-ingredients on the coverage and IDF-retention terms:

* coverage = abs(P intersect R) / (abs(R) + 3)
* IDF retention = IDF(P intersect R) / (IDF(R) + 3 x mean IDF(R))
* Jaccard is IDF-weighted (next subsection); the default weights (0.35 / 0.15 / 0.50) are unchanged.

A 2-ingredient recipe can now reach at most 40% coverage credit, a 10-ingredient recipe 77%. Lambda was chosen from {0, 1, 2, 3, 5} on a validation split (298 sessions with targets disjoint from the test set), not on the reported test sessions. The ledger penalties and the frontend what-if simulator use the same formula; the breakdown returns `smoothing_lambda` so they stay in sync.

### IDF-weighted Jaccard

The Jaccard term of the proposed score was changed from |P n R| / |P u R| to IDF(P n R) / IDF(P u R), so a shared rare ingredient counts for more than a shared staple and unused staples in a large pantry cost less than unused specialty items. The separate "Unweighted Jaccard" baseline keeps the plain definition. On the validation split this raised MRR by 0.02-0.07 at every weight setting with essentially unchanged missing-ingredient counts, so it was adopted.

| Proposed solver variant (test set) | Hit@5 | Hit@10 | MRR | MMIC@5 |
|---|---:|---:|---:|---:|
| Unsmoothed, plain Jaccard | 24.8% | 36.1% | 0.184 | 0.22 |
| Smoothed (3), plain Jaccard | 60.2% | 68.6% | 0.420 | 0.89 |
| Smoothed (3), IDF-weighted Jaccard (default weights, reported above) | 62.7% | 70.8% | 0.443 | 0.88 |
| Same, weights 0.25 / 0.35 / 0.40 (sensitivity, not the default) | 67.7% | 75.7% | 0.494 | 1.08 |

Shifting weight toward Jaccard helps further but raises missing ingredients; the default weights were kept.

### Interpretation

* **Hit@K / MRR:** TF-IDF cosine is still clearly best. The proposed solver now beats plain Jaccard on Hit@5 and Hit@10 (62.7 vs 56.0 and 70.8 vs 63.7) and is level with it on MRR (0.443 vs 0.446).
* **MMIC:** the proposed solver's top 5 need 0.88 missing ingredients on average, against 1.91 for TF-IDF and 2.95 for Jaccard, so it is still the best at "cook it now".
* **Trade-off:** this is a real precision-versus-cookability trade-off, not a free win. Increasing lambda raises Hit@K and MRR but also raises missing-ingredient counts.
* **Weight sensitivity:** a grid search on the validation split (`tune_weights.py`, run with smoothing on) selects alpha 0.0, beta 0.9, gamma 0.1, i.e. almost pure IDF-weighted Jaccard (pure Jaccard reaches validation MRR 0.589, close to TF-IDF-level), at the cost of more missing ingredients. That would hurt the coverage and IDF behaviour the proposal is about, so the proposal's default weights were kept. The tuned weights are not used for any reported result.

### Latency (1,000 queries, in-process, 227,482 recipes, about 66,000 candidates per query)

| Algorithm | Mean | Median | p95 | p99 | Under 50 ms |
|---|---:|---:|---:|---:|---:|
| Proposed IDF Solver | 21.1 ms | 19.1 ms | 35.8 ms | 43.8 ms | 99.7% |
| TF-IDF Cosine | 16.7 ms | 15.6 ms | 26.6 ms | 32.0 ms | 100% |
| Unweighted Jaccard | 12.8 ms | 12.0 ms | 21.2 ms | 25.6 ms | 100% |
| Popularity | 13.5 ms | 12.3 ms | 24.3 ms | 29.5 ms | 100% |

Each query covers candidate generation, pruning, scoring and ledgers for the top 10. Network and serialization time are excluded. The benchmark is single-process.

## Verification Completed

| Check | Result |
|---|---|
| Backend tests | 9 of 9 passed, including a check that the vectorized scorer (with and without smoothing) matches a brute-force reference, the IDF-weighted Jaccard variant, a check that smoothing reduces small-recipe dominance, ranking determinism, and end-to-end constraint satisfaction |
| Data pipeline | Full dataset built successfully (about 70 s with 4 worker processes, 103 s single-process; output verified identical) |
| API smoke test | /health, /recommend (all four algorithms) and /evaluation/summary return valid responses on the full corpus |
| Offline evaluation | 992 sessions on real interaction histories (about 50 s with 4 worker processes versus 153 s single-process; results verified identical) |
| Latency benchmark | 1,000 queries |
| Frontend build | `tsc && vite build` passes with no TypeScript errors (Node 26, run after the final frontend edits) |
| UI check on the full corpus | Run in a browser: header shows 227,482 recipes, 12 recommendations return in about 27-43 ms, ledger opens, no console errors, the Evaluation Benchmark tab shows the report numbers |
| What-if simulator | Ticking "Dijon Mustard" in the UI gave 65.0%; the backend scoring the same pantry returned 65.03 (formula check over 3 more recipes: max difference 0.005) |
| Docker Compose | **Not run** (Docker not installed on this machine) |

## Changes Made for Full-Scale Data

* Scoring rewritten as sparse-matrix operations (about 100x faster than the per-row loop, which would not scale to 227k recipes).
* Constraint pruning uses precomputed NumPy columns instead of copying DataFrame rows.
* TF-IDF baseline rebuilt on ingredient-level terms; the earlier version used multi-word vocabulary terms with a unigram tokenizer, so most multi-word ingredients never matched.
* Ingredient canonicalization: fixed singularisation errors (for example couscous, hummus, molasses) and added "oes/ches/shes" plurals; allergen detection no longer flags plant milks, nut butters, or rice/almond/corn flour.
* Rating 0 ("review without a rating") excluded from popularity; duplicate recipe IDs dropped; names and steps tidied.
* Rarity tiers use occurrence-weighted IDF terciles (vocabulary-percentile tiers were degenerate because most vocabulary entries are one-off strings).
* Parallel execution: the evaluation harness and the ingredient-cleaning step of the build use process pools (`--workers`, default min(4, cores - 1)). The machine has 7.8 GB RAM, so workers use a slim copy of the corpus and the default is capped at 4.
* Added additive smoothing and an IDF-weighted Jaccard term to the proposed score (above). The what-if simulator and ledger use the same formulas; the API returns `smoothing_lambda` and `pantry_idf_total` for it.
* The evaluation endpoint no longer returns invented fallback numbers when no report exists; it returns 404.

## Known Limitations

1. The proposed solver does not outperform TF-IDF cosine at held-out recipe recovery (Hit@10 70.8% vs 84.6%) and only matches plain Jaccard on MRR. It still leans toward smaller recipes than the baselines do.
2. Allergen tagging is keyword-based and approximate; it may miss unusual ingredient names.
3. CVR is 100% by construction.
4. The evaluation pantry is built from real histories plus part of the target, so it is a simulation, not observed pantries.
5. Docker Compose was not run (Docker is not installed on the build machine); the Dockerfiles and `.dockerignore` files are written but untested.
6. `artifacts/recipes_clean.pkl` is 213 MB and `recipes_clean.parquet` 85 MB. Both are now in `.gitignore` and are rebuilt by `build_artifacts.py`, but git still tracks them from earlier commits until they are removed from the index.

## Final Assessment

All proposed components are implemented and run on the full dataset at interactive speed. The proposal's central claim, that IDF-weighted pantry matching beats the baselines, is **only partly supported**: the solver beats Jaccard and popularity on Hit@K and has by far the fewest missing ingredients, but TF-IDF cosine recovers the held-out recipe more often. The honest framing is that the solver optimises "cook it now with what you have", and TF-IDF optimises "most similar to what you cooked before".
