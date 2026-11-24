# Explainable Session-Based Pantry Constraint Solver

## Project Report and Proposal Compliance Review

**Prepared:** 24 November 2026  
**Version:** 2.1 (full Food.com dataset, refactored code, corrected allergen tagging)

## Executive Summary

The Explainable Session-Based Pantry Constraint Solver is implemented end to end and runs on the **full Food.com dataset: 227,482 recipes (231,637 before cleaning), 12,380 canonical ingredients and 1,132,367 interactions**. It has a React/TypeScript frontend, a FastAPI backend, an inverted ingredient index, deterministic set-theoretic and IDF scoring, three baselines, hard-constraint pruning, itemized ledgers and an offline evaluation harness.

Two findings should be read before the numbers.

1. The first full-scale run showed the proposed solver heavily biased toward tiny recipes (2-4 ingredients that are trivially "100% covered"), which gave it the worst held-out recovery of the three similarity methods (Hit@10 37%). Additive smoothing and an IDF-weighted Jaccard term fixed most of this (Hit@10 71%).
2. Even after the fix, **TF-IDF cosine is clearly better at recovering the held-out recipe**. The proposed solver beats unweighted Jaccard and popularity on Hit@K and wins clearly on the "few missing ingredients" metric. Both results are reported as measured.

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
| Pantry coverage score | Implemented | abs(P intersect R) / (abs(R) + lambda), with smoothing lambda = 3. |
| Jaccard similarity | Implemented | IDF-weighted in the proposed score; the plain form is the Jaccard baseline. |
| IDF missing-item penalty | Implemented | IDF-weighted retention of the recipe (1 minus the IDF-weighted missing share), smoothed. |
| Hard constraints | Implemented, partly | Max time, max calories, min protein PDV and six allergen exclusions. Fat, sugar, sodium and carb limits are not exposed, though the data is stored. |
| TF-IDF cosine baseline | Implemented | Ingredient-level TF-IDF vector space model (each canonical ingredient is one term). |
| Unweighted Jaccard baseline | Implemented | Selectable in the API and the frontend. |
| Popularity baseline | Implemented | Bayesian average of real ratings (zero-star "no rating" rows excluded). |
| Ledger explanations | Implemented | Matched and missing items, rarity tiers (occurrence-weighted IDF terciles), per-item penalties, constraint checks. |
| What-if simulation | Implemented | The frontend recomputes the score as missing items are marked bought, using the same formula as the backend. |
| Offline evaluation harness | Implemented | Temporal leave-one-out on real user histories: Hit@5, Hit@10, MRR, MMIC@5/10, CVR. |
| 1,000-session benchmark | Implemented | 992 valid sessions (8 rejected for having fewer than 3 target ingredients); `artifacts/evaluation_report.json`. |
| Evaluation dashboard | Implemented | Frontend compares all four algorithms and marks the best value per metric. |
| Latency target (under 50 ms) | Met in-process | 1,000 queries: mean 21 ms, p95 35 ms for the proposed solver (`artifacts/latency_report.json`). Excludes HTTP overhead. |
| Docker deployment | Written, not run | `docker-compose.yml` and both Dockerfiles exist; Docker is not installed on the build machine. |

## System Architecture

The repository is a decoupled monorepo:

- **Frontend** (React, TypeScript, Tailwind): pantry builder, limits and scoring panel, recipe cards, ledger dialog with what-if simulator, benchmark dashboard.
- **Backend** (FastAPI): `/health`, `/ingredients/autocomplete`, `/recommend`, `/evaluation/summary`.
- **Engine** (`backend/app/engine`): `text.py` (ingredient canonicalization, allergen tagging), `indexer.py` (candidates and pruning), `scorer.py` (proposed solver and baselines, vectorized with sparse matrices), `explainer.py` (ledgers).
- **Artifacts**: precomputed pickle, Parquet and JSON files, loaded once at startup through `backend/app/artifacts.py`, which the API, scripts and tests share.

The scoring flow is:

1. Resolve pantry strings to canonical ingredient IDs.
2. Generate candidate recipes through the inverted-index union.
3. Prune candidates using time, calorie, protein and allergen constraints.
4. Rank candidates with the proposed solver or a baseline.
5. Build deterministic ledgers and constraint checks for the top results.

## Evaluation Methodology

Temporal leave-one-out on real interactions (`backend/scripts/run_evaluation.py`, seed 42):

1. Take users with at least 4 liked recipes (rating 4 or more) in the corpus (25,069 users) and sample sessions from them.
2. Hold out each user's **most recent** liked recipe as the target.
3. Session pantry = ingredients of the user's 2 previous liked recipes plus a random 70% or 85% of the target's ingredients.
4. Constraints are derived from the target so it is always feasible: max time and calories, and for half the sessions also a minimum protein and 1-2 allergen exclusions the target does not contain.
5. Each algorithm ranks all feasible candidates (mean 54,188 per session). Hit@K and MRR use the full ranking.
6. CVR re-checks every top-10 recommendation against all constraints, independently of the pruning code.

**What this protocol measures:** whether a method recovers the recipe the user actually cooked next, given that the pantry already holds most of its ingredients. It rewards similarity to one specific recipe. It does not directly reward "cook something with the fewest missing items", which is what the proposed solver optimises. MMIC measures that second goal.

## Benchmark (992 sessions, 227,482 recipes)

| Algorithm | Hit@5 | Hit@10 | MRR | MMIC@5 | MMIC@10 | CVR |
|---|---:|---:|---:|---:|---:|---:|
| Proposed IDF Solver (0.35 / 0.15 / 0.50, smoothing 3, IDF-weighted Jaccard) | 63.0% | 70.6% | 0.441 | 0.89 | 1.11 | 100% |
| TF-IDF Cosine | 77.4% | 84.3% | 0.596 | 1.93 | 2.31 | 100% |
| Unweighted Jaccard | 55.4% | 62.6% | 0.439 | 2.96 | 3.37 | 100% |
| Popularity | 0.8% | 0.9% | 0.006 | 7.08 | 6.80 | 100% |

MMIC = mean missing ingredients per recommended recipe (lower is better). CVR is 100% by construction of the pruning engine; it verifies constraint correctness and says nothing about ranking quality.

### Small-recipe bias and its fix

Without smoothing, a fully covered 2-ingredient recipe scores near 100%, so tiny recipes (for example a 2-ingredient garlic oil or a 4-ingredient onion salad) filled the top ranks. The fix is additive smoothing with lambda = 3 pseudo-ingredients on the coverage and IDF-retention terms:

* coverage = abs(P intersect R) / (abs(R) + 3)
* IDF retention = IDF(P intersect R) / (IDF(R) + 3 x mean IDF(R))

A 2-ingredient recipe can now reach at most 40% coverage credit, a 10-ingredient recipe 77%. Lambda was chosen from {0, 1, 2, 3, 5} on a validation split (sessions whose targets are disjoint from the test set), not on the reported test sessions.

### IDF-weighted Jaccard

The Jaccard term of the proposed score is IDF(P intersect R) / IDF(P union R) instead of the plain set ratio, so a shared rare ingredient counts for more than a shared staple. The "Unweighted Jaccard" baseline keeps the plain definition. On the validation split this raised MRR by 0.02-0.07 at every weight setting with essentially unchanged missing-ingredient counts, so it was adopted.

| Proposed solver variant (test set) | Hit@5 | Hit@10 | MRR | MMIC@5 |
|---|---:|---:|---:|---:|
| Unsmoothed, plain Jaccard | 25.5% | 37.1% | 0.183 | 0.23 |
| Smoothed (3), plain Jaccard | 60.5% | 68.0% | 0.420 | 0.90 |
| Smoothed (3), IDF-weighted Jaccard (default, reported above) | 63.0% | 70.6% | 0.441 | 0.89 |
| Same, weights 0.25 / 0.35 / 0.40 (sensitivity, not the default) | 67.5% | 75.3% | 0.490 | 1.09 |

Shifting weight toward Jaccard helps further but raises missing ingredients, so the default weights were kept.

### Interpretation

* **Hit@K / MRR:** TF-IDF cosine is clearly best. The proposed solver beats unweighted Jaccard on Hit@5 and Hit@10 (63.0 vs 55.4 and 70.6 vs 62.6) and is level with it on MRR (0.441 vs 0.439).
* **MMIC:** the proposed solver's top 5 need 0.89 missing ingredients on average, against 1.93 for TF-IDF and 2.96 for Jaccard, so it is the best at "cook it now".
* **Trade-off:** this is a precision-versus-cookability trade-off, not a free win. Increasing lambda raises Hit@K and MRR but also raises missing-ingredient counts.
* **Weight sensitivity:** a grid search on the validation split (`tune_weights.py`) selects alpha 0.0, beta 1.0, gamma 0.0, i.e. pure IDF-weighted Jaccard (validation MRR 0.602, close to TF-IDF), at the cost of more missing ingredients. That drops the coverage and IDF-penalty behaviour the proposal is about, so the proposal's default weights were kept. The tuned weights are not used for any reported result.

### Latency (1,000 queries, in-process, 227,482 recipes, about 67,000 candidates per query)

| Algorithm | Mean | Median | p95 | p99 | Under 50 ms |
|---|---:|---:|---:|---:|---:|
| Proposed IDF Solver | 21.0 ms | 18.9 ms | 34.9 ms | 42.4 ms | 99.6% |
| TF-IDF Cosine | 21.1 ms | 17.3 ms | 41.0 ms | 67.9 ms | 97.5% |
| Unweighted Jaccard | 13.5 ms | 12.6 ms | 23.2 ms | 27.6 ms | 100% |
| Popularity | 13.7 ms | 12.8 ms | 23.6 ms | 29.1 ms | 100% |

Each query covers candidate generation, pruning, scoring and ledgers for the top 10. Network and serialization time are excluded. The benchmark is single-process, and timings on the build machine vary by roughly 20% between runs.

## Verification Completed

| Check | Result |
|---|---|
| Backend tests | 27 of 27 pass: ingredient and allergen rules, candidate generation and pruning, the vectorized scorer against a brute-force reference (with and without smoothing and IDF-weighted Jaccard), ranking determinism, ledgers, end-to-end constraint satisfaction, and every HTTP endpoint |
| Refactor safety | The refactored build pipeline reproduces the previous artifacts exactly (vocabulary, IDF, inverted index, TF-IDF matrix, every recipe column) except the intended allergen-flag fix |
| Data pipeline | Full dataset built in about 70 s with 4 worker processes |
| Offline evaluation | 992 sessions on real interaction histories (about 50 s with 4 worker processes) |
| Latency benchmark | 1,000 queries |
| Frontend build | `tsc && vite build` passes with no TypeScript errors |
| UI check on the full corpus | Desktop and mobile widths checked in a browser: recommendations, all four scoring methods, ledger dialog (including Escape to close), benchmark tab; no console errors |
| What-if simulator | Ticking "Dijon Mustard" gives 65.0% in the UI; the backend scoring the same pantry returns 65.03 |
| Docker Compose | **Not run** (Docker is not installed on this machine) |

## Changes Made for Full-Scale Data

* Scoring rewritten as sparse-matrix operations (about 100x faster than the per-row loop, which would not scale to 227k recipes).
* Constraint pruning uses precomputed NumPy columns instead of copying DataFrame rows.
* TF-IDF baseline rebuilt on ingredient-level terms; the earlier version used multi-word vocabulary terms with a unigram tokenizer, so most multi-word ingredients never matched.
* Ingredient canonicalization: fixed singularisation errors (for example couscous, hummus, molasses) and added "oes/ches/shes" plurals.
* Allergen tagging no longer flags plant milks, nut butters, cream of tartar or gluten-free flours as dairy or gluten. This fix was described in version 2.0 of this report but had not actually been applied to the build; it is now, and it changed 4,598 dairy flags and 794 gluten flags (all removals). All numbers in this version are from the corrected data.
* Rating 0 ("review without a rating") excluded from popularity; duplicate recipe IDs dropped; names and steps tidied.
* Rarity tiers use occurrence-weighted IDF terciles (vocabulary-percentile tiers were degenerate because most vocabulary entries are one-off strings).
* Additive smoothing and an IDF-weighted Jaccard term in the proposed score (above). The ledger and the what-if simulator use the same formulas; the API returns `smoothing_lambda` and `pantry_idf_total` for the simulator.
* Parallel execution: the evaluation harness and the ingredient-cleaning step of the build use process pools (`--workers`, default min(4, cores - 1), capped because the machine has 7.8 GB RAM).
* The evaluation endpoint returns 404 instead of invented fallback numbers when no report exists.
* Code refactor: one shared artifact loader, ingredient rules in their own module, the build pipeline split into small steps, and the frontend reorganized (shared algorithm labels, pantry data and score function; ledger dialog fixed to follow React's hook rules and to close on Escape).

## Known Limitations

1. The proposed solver does not outperform TF-IDF cosine at held-out recipe recovery (Hit@10 70.6% vs 84.3%) and only matches unweighted Jaccard on MRR. It still leans toward smaller recipes than the baselines do.
2. Allergen tagging is keyword-based and approximate; it may miss unusual ingredient names.
3. CVR is 100% by construction.
4. The evaluation pantry is built from real histories plus part of the target, so it is a simulation, not observed pantries.
5. Docker Compose was not run; the Dockerfiles are written but untested.
6. The large recipe files (`recipes_clean.pkl`, 213 MB; `recipes_clean.parquet`, 85 MB) are not in git and must be rebuilt with `build_artifacts.py`. One 85 MB copy of the Parquet file remains in the git history from an earlier commit.

## Final Assessment

All proposed components are implemented and run on the full dataset at interactive speed. The proposal's central claim, that IDF-weighted pantry matching beats the baselines, is **only partly supported**: the solver beats Jaccard and popularity on Hit@K and has by far the fewest missing ingredients, but TF-IDF cosine recovers the held-out recipe more often. The honest framing is that the solver optimises "cook it now with what you have", while TF-IDF optimises "most similar to what you cooked before".
