# Explainable Session-Based Pantry Constraint Solver

Tell it what is in your pantry and what limits you have (time, calories, protein, allergens), and it ranks
recipes from the full Food.com dataset (227,482 recipes) by how well your pantry covers them. Every score
comes with an itemized ledger: which ingredients matched, what is missing, how many points each missing
item costs, and which constraints were checked. No learned or black-box model is involved.

| Member | Roll number | Area |
|---|---|---|
| Syed Ashhad Hassan | Data engineering and inverted indexing |
| Saad Shakeel | Core solver, baselines and offline evaluation |
| Muhammad Bilal | FastAPI backend and explanation engine |
| Meeran Uz Zaman | React/TypeScript frontend |

Documents: [proposal](docs/RS_Proposal.pdf) · [project report](docs/PROJECT_REPORT.md)
([PDF](docs/PROJECT_REPORT.pdf), [Word](docs/PROJECT_REPORT.docx)) · [original design plan](docs/DESIGN_PLAN.md)

## How it works

1. **Resolve** pantry names to canonical ingredient ids.
2. **Generate candidates**: every recipe that shares at least one pantry ingredient (inverted index union).
3. **Prune** with hard constraints: max prep time, max calories, min protein, excluded allergens.
4. **Score** the survivors with the proposed solver or one of three baselines.
5. **Explain** the top results with a deterministic ledger.

### Proposed score

$$\text{Match}(P,R) = 100\,\big(\alpha\,C + \beta\,J + \gamma\,W\big)$$

| Term | Formula | Meaning |
|---|---|---|
| Coverage $C$ | $\dfrac{\lvert P\cap R\rvert}{\lvert R\rvert + \lambda}$ | share of the recipe you already have |
| Jaccard $J$ | $\dfrac{\text{IDF}(P\cap R)}{\text{IDF}(P\cup R)}$ | IDF-weighted overlap, so shared rare items count more than shared staples |
| Retention $W$ | $\dfrac{\text{IDF}(P\cap R)}{\text{IDF}(R) + \lambda\,\overline{\text{IDF}}(R)}$ | missing a rare ingredient costs more than missing salt |

Defaults: $\alpha = 0.35$, $\beta = 0.15$, $\gamma = 0.50$, smoothing $\lambda = 3$. The smoothing stops tiny
2–4 ingredient recipes from winning just because they are trivially "100% covered". Ties break on the
Bayesian average rating ($m = 10$), so ranking is fully deterministic.

**Baselines:** ingredient-level TF-IDF cosine, unweighted Jaccard, and Bayesian popularity.

**Ledger penalty** for a missing ingredient $i$:
$\Delta(i) = -100\left(\dfrac{\alpha}{\lvert R\rvert + \lambda} + \gamma\,\dfrac{\text{IDF}(i)}{\text{IDF}(R) + \lambda\,\overline{\text{IDF}}(R)}\right)$.

## Results

Temporal leave-one-out on real Food.com user histories: 992 sessions. Each session holds out a user's most
recent liked recipe; the pantry is their two previous liked recipes plus 70–85% of the held-out one.

| Algorithm | Hit@5 | Hit@10 | MRR | Missing items in top 5 |
|---|---:|---:|---:|---:|
| **Proposed IDF solver** | 63.0% | 70.6% | 0.441 | **0.89** |
| TF-IDF cosine | **77.4%** | **84.3%** | **0.596** | 1.93 |
| Unweighted Jaccard | 55.4% | 62.6% | 0.439 | 2.96 |
| Bayesian popularity | 0.8% | 0.9% | 0.006 | 7.08 |

TF-IDF cosine is best at recovering the recipe the user actually cooked next. The proposed solver beats
plain Jaccard and popularity on Hit@K and recommends recipes needing far fewer missing ingredients. Every
returned recipe satisfies every constraint (checked independently). Latency on the full corpus, in process:
mean 21 ms, p95 35 ms for the proposed solver (`artifacts/latency_report.json`). Details and limitations
are in the [project report](docs/PROJECT_REPORT.md).

## Running it

You need Python 3.12 and Node.js 20+.

### 1. Data

Download `RAW_recipes.csv` and `RAW_interactions.csv` from the Kaggle dataset
[Food.com Recipes and User Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)
into `data_raw/`. Without them the pipeline falls back to a small synthetic dataset so everything still runs.

### 2. Backend

```bash
pip install -r backend/requirements.txt
python backend/scripts/build_artifacts.py          # about 1 minute on the full dataset
python -m uvicorn backend.app.main:app --port 8000 # API docs at http://localhost:8000/docs
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev                                        # http://localhost:5173 (proxies /api to :8000)
```

### Docker

```bash
docker compose up --build                          # frontend on :5173, backend on :8000
```

Build the artifacts first; the backend image copies `artifacts/`.

### Tests and benchmarks

```bash
python backend/tests/run_tests.py                       # 27 tests: text rules, engine, HTTP API
python backend/scripts/run_evaluation.py --workers 4    # -> artifacts/evaluation_report.json
python backend/scripts/run_latency_benchmark.py         # -> artifacts/latency_report.json
python backend/scripts/tune_weights.py                  # validation-split weight sweep (reference only)
```

## Repository layout

```text
backend/
  app/
    main.py            FastAPI app; loads artifacts at startup
    artifacts.py       artifact loading and engine wiring, shared by the API, scripts and tests
    config.py          paths, solver defaults (weights, smoothing), server settings
    schemas.py         request and response models
    api/               /health, /ingredients/autocomplete, /recommend, /evaluation/summary
    engine/
      text.py          ingredient canonicalization and allergen tagging
      indexer.py       candidate generation and constraint pruning
      scorer.py        proposed solver and baselines (sparse, vectorized)
      explainer.py     itemized ledgers
  scripts/             build_artifacts, run_evaluation, run_latency_benchmark, tune_weights, sample_data
  tests/
frontend/src/
  App.tsx              layout and state
  components/          PantryBuilder, ConstraintPanel, RecipeCard, ReceiptLedger, EvalDashboard
  lib/                 algorithm labels, pantry shelves, client-side copy of the score for the what-if simulator
artifacts/             generated indexes and reports (the two large recipe files are gitignored)
docs/                  proposal, report, original design plan
```
