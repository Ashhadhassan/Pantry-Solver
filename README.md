# Explainable Session-Based Pantry Constraint Solver

A decoupled, end-to-end recommendation engine and interactive constraint solver for recipes with deterministic ingredient ledgers and offline benchmarking.

**Project Team:**
* Syed Ashhad Hassan — Data Engineering & Inverted Indexing
* Saad Shakeel — Core Solver, Baselines & Offline Evaluation
* Muhammad Bilal — FastAPI Backend & Explanation Engine
* Meeran Uz Zaman — React/TypeScript Frontend UI & UX

---

## 1. System Architecture

```text
pantry-constraint-solver/
├── SYSTEM_IMPLEMENTATION_PLAN.md   # Architectural & Mathematical Specification
├── artifacts/                      # Precomputed offline indexes & cleaned datasets
│   ├── recipes_clean.parquet       # Cleaned & normalized recipe catalog
│   ├── inverted_index.pkl          # Sparse inverted index: ingredient ID -> recipe IDs
│   ├── idf_dictionary.pkl          # Global smooth IDF dictionary
│   ├── tfidf_baseline.pkl          # Baseline 1 TF-IDF vectorizer & matrix
│   ├── ingredient_vocab.json       # Vocabulary, IDF percentiles & autocomplete list
│   └── evaluation_report.json      # Offline Leave-One-Out benchmark results
├── data_raw/                       # Raw Food.com Kaggle CSVs (gitignored)
├── backend/                        # Standalone Python FastAPI Backend
│   ├── app/
│   │   ├── main.py                 # FastAPI app entry, CORS, lifespan loader
│   │   ├── config.py               # Paths, default weights, configurations
│   │   ├── schemas.py              # Pydantic request/response models
│   │   ├── api/                    # REST endpoints (health, recommend, pantry, eval)
│   │   └── engine/
│   │       ├── indexer.py          # Candidate union & hard constraint pruning
│   │       ├── scorer.py           # Proposed Set-Theoretic + IDF Solver & 3 Baselines
│   │       └── explainer.py        # Deterministic ledger penalty attribution
│   ├── scripts/
│   │   ├── build_artifacts.py      # Offline ETL & precomputed indexing pipeline
│   │   ├── run_evaluation.py       # Temporal leave-one-out evaluation on real user interactions
│   │   ├── run_latency_benchmark.py# 1,000-query latency benchmark (mean/median/p95/p99)
│   │   └── tune_weights.py         # Validation-split sensitivity sweep of (alpha, beta, gamma)
│   ├── tests/                      # Automated test suite
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                       # Standalone React + TypeScript + Tailwind SPA
│   ├── src/
│   │   ├── api/solverClient.ts     # REST client communicating with FastAPI
│   │   ├── components/             # PantryBuilder, ConstraintPanel, RecipeCard, ReceiptLedger, EvalDashboard
│   │   ├── types/api.ts            # TypeScript interfaces matching backend models
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── Dockerfile
└── docker-compose.yml              # One-command orchestration (Backend: 8000, Frontend: 5173)
```

---

## 2. Mathematical Formulation

### 2.1 Candidate Generation & Hard Constraint Pruning
$$\mathcal{C}_0 = \bigcup_{i \in P} \text{Index}(i)$$
$$\mathcal{C} = \left\{ r \in \mathcal{C}_0 \;\middle|\; (\text{minutes}_r \le t_{\max}) \land (\text{calories}_r \le c_{\max}) \land (\text{protein}_r \ge p_{\min}) \land (A_r \cap A_{\text{excl}} = \emptyset) \right\}$$

### 2.2 Proposed Solver
$$\text{MatchScore}(P, R) = 100 \times \left( \alpha S_{\text{cov}}(P, R) + \beta S_{\text{jac}}(P, R) + \gamma S_{\text{IDF}}(P, R) \right)$$
* $S_{\text{cov}}(P, R) = \frac{|P \cap R|}{|R|}$ (Pantry Coverage)
* $S_{\text{jac}}(P, R) = \frac{|P \cap R|}{|P \cup R|}$ (Jaccard Similarity)
* $S_{\text{IDF}}(P, R) = \frac{\sum_{i \in (P \cap R)} \text{IDF}(i)}{\sum_{i \in R} \text{IDF}(i)}$ (IDF Retention)
* Default weights: $\alpha = 0.35, \beta = 0.15, \gamma = 0.50$
* Deterministic tie-breaking using Bayesian rating: $\text{PopScore}(r) = \frac{v_r R_r + m C}{v_r + m}$ ($m=10$).

### 2.3 Benchmark Baselines
1. **Baseline 1 — TF-IDF Cosine**: $\text{Score}_{\text{Cosine}}(P, R) = 100 \times \frac{\mathbf{v}_P \cdot \mathbf{v}_R}{\|\mathbf{v}_P\|_2 \|\mathbf{v}_R\|_2}$
2. **Baseline 2 — Unweighted Jaccard**: $\text{Score}_{\text{Jaccard}}(P, R) = 100 \times \frac{|P \cap R|}{|P \cup R|}$
3. **Baseline 3 — Bayesian Popularity**: Filtered to $|P \cap R| \ge 1$ and ranked by $\text{PopScore}(R)$.

### 2.4 Deterministic Ledger Attribution
For each missing ingredient $i \in (R \setminus P)$:
$$\Delta \text{Score}(i) = -100 \times \left( \frac{\alpha}{|R|} + \gamma \frac{\text{IDF}(i)}{\sum_{j \in R} \text{IDF}(j)} \right)$$

---

## 3. Quickstart & Execution Instructions

### 3.1 Python Backend Setup
```bash
# Install dependencies
pip install -r backend/requirements.txt

# Run automated tests
python backend/tests/run_tests.py

# Build precomputed artifacts (needs data_raw/RAW_recipes.csv + RAW_interactions.csv from Kaggle;
# falls back to a small synthetic seed dataset if they are absent)
python backend/scripts/build_artifacts.py

# Run offline simulation benchmark
python backend/scripts/run_evaluation.py --sessions 1000 --workers 4   # parallel; omit for the default

# Run 1,000-query latency benchmark -> artifacts/latency_report.json
python backend/scripts/run_latency_benchmark.py

# Start FastAPI server on port 8000
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3.2 Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

### 3.3 Docker Compose Deployment
```bash
docker-compose up --build
```
* Backend API: `http://localhost:8000` (Swagger UI at `/docs`)
* Frontend Client: `http://localhost:5173`
