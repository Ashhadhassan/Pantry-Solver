# Design Plan: Explainable Session-Based Pantry Constraint Solver

> **Note:** this is the original design plan written before implementation. The built system
> differs in a few places (additive smoothing and an IDF-weighted Jaccard term in the proposed
> score, ingredient-level TF-IDF, real-user evaluation protocol). See the
> [README](../README.md) and [project report](PROJECT_REPORT.md) for the system as built.

**Project Team:**
* Syed Ashhad Hassan
* Saad Shakeel
* Muhammad Bilal
* Meeran Uz Zaman

---

## 1. System Overview & Decoupled Architecture

The **Explainable Session-Based Pantry Constraint Solver** is architected as a strictly decoupled client-server system. The computation engine and API reside in an isolated Python backend (`/backend`), while the interactive user interface resides in a standalone Single Page Application (`/frontend`). The two systems communicate strictly over stateless HTTP/JSON REST endpoints.

### 1.1 High-Level Data Flow
```text
+-------------------------------------------------------------------------+
|                        FRONTEND CLIENT (React + TS)                     |
|  [Pantry Tag Input]  [Hard Constraint Sliders]  [Algorithm Selector]    |
+------------------------------------+------------------------------------+
                                     |
                         HTTP POST /api/v1/recommend
                         HTTP GET  /api/v1/ingredients
                                     |
                                     v
+-------------------------------------------------------------------------+
|                        BACKEND API (Python + FastAPI)                   |
|  1. Inverted Index Candidate Lookup  -->  2. Hard Constraint Pruning    |
|  3. Set-Theoretic & IDF Scoring      -->  4. Ledger Explanation Builder |
+------------------------------------+------------------------------------+
                                     |
                          In-Memory Read on Startup
                                     |
                                     v
+-------------------------------------------------------------------------+
|                    PRECOMPUTED ARTIFACT STORE (/artifacts)              |
|  - recipes_clean.parquet             - inverted_index.pkl               |
|  - idf_dictionary.pkl                - tfidf_matrix.npz                 |
|  - ingredient_vocab.json             - benchmark_results.json           |
+-------------------------------------------------------------------------+
```

### 1.2 Monorepo Directory Structure
```text
pantry-constraint-solver/
├── artifacts/                      # Generated offline indexes & cleaned datasets
│   ├── recipes_clean.parquet
│   ├── inverted_index.pkl
│   ├── idf_dictionary.pkl
│   ├── tfidf_baseline.pkl
│   ├── ingredient_vocab.json
│   └── evaluation_report.json
├── data_raw/                       # Raw Kaggle Food.com CSV files (gitignored)
│   ├── RAW_recipes.csv
│   └── RAW_interactions.csv
├── backend/                        # Standalone Python FastAPI Backend
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI app entry, CORS, lifespan loader
│   │   ├── config.py               # Environment variables & path configs
│   │   ├── schemas.py              # Pydantic request/response models
│   │   ├── api/
│   │   │   ├── routes_recommend.py # Recommendation & explanation endpoints
│   │   │   ├── routes_pantry.py    # Ingredient autocomplete endpoints
│   │   │   └── routes_eval.py      # Offline evaluation metrics endpoint
│   │   └── engine/
│   │       ├── indexer.py          # Inverted index & candidate pruning
│   │       ├── scorer.py           # Proposed IDF Solver + 3 Baselines
│   │       └── explainer.py        # Deterministic ledger template generator
│   ├── scripts/
│   │   ├── build_artifacts.py      # Offline ETL & indexing pipeline
│   │   └── run_evaluation.py       # Offline simulation & evaluation harness
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                       # Standalone React + TypeScript Frontend
│   ├── src/
│   │   ├── api/
│   │   │   └── solverClient.ts     # Axios/Fetch wrapper for FastAPI endpoints
│   │   ├── components/
│   │   │   ├── PantryBuilder.tsx   # Autocomplete tag selector for pantry
│   │   │   ├── ConstraintPanel.tsx # Sliders for time, calories, allergens
│   │   │   ├── RecipeCard.tsx      # Ranked recipe card + score breakdown
│   │   │   ├── ReceiptLedger.tsx   # Itemized visual explanation modal/drawer
│   │   │   └── EvalDashboard.tsx   # Charts comparing Solver vs. Baselines
│   │   ├── types/
│   │   │   └── api.ts              # TypeScript interfaces matching Pydantic
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── Dockerfile
└── docker-compose.yml              # Orchestrates frontend (port 5173) & backend (port 8000)
```

---

## 2. Offline Data Engineering & Indexing Pipeline

Before starting the FastAPI server, `backend/scripts/build_artifacts.py` processes the Kaggle Food.com dataset (`RAW_recipes.csv` with $\approx 230,000$ recipes and `RAW_interactions.csv` with $\approx 1.1\times 10^6$ interactions) into fast, memory-mapped artifacts.

### 2.1 Recipe Cleaning & Normalization Rules
1. **Structural Filtering**:
   * Drop recipes where `minutes` $\le 0$ or `minutes` $> 1440$ ($24$ hours) to remove corrupted outliers.
   * Drop recipes with fewer than $2$ ingredients or empty preparation steps.
2. **Nutritional Unpacking**:
   * Parse the `nutrition` string column `[calories, total_fat_pdv, sugar_pdv, sodium_pdv, protein_pdv, saturated_fat_pdv, carbs_pdv]` into $7$ explicit `float32` columns.
   * Filter out recipes with `calories` $\le 0$ or `calories` $> 5000$ per serving.
3. **Ingredient Canonicalization**:
   * Convert strings to lowercase, strip punctuation, remove parenthetical remarks, and lemmatize plural tokens (e.g., `"fresh roma tomatoes"` $\rightarrow$ `"roma tomato"`).
   * Assign every unique canonical ingredient an integer ID $i \in \{0, 1, \dots, |V|-1\}$ and store the mapping in `ingredient_vocab.json`.
4. **Deterministic Allergen & Dietary Tagging**:
   * Match canonical ingredient sets against curated keyword dictionaries to populate boolean bitmasks per recipe:
     * `contains_dairy`, `contains_gluten`, `contains_nuts`, `contains_eggs`, `contains_shellfish`, `contains_soy`.

### 2.2 Popularity Aggregation from `RAW_interactions.csv`
To power the **Interaction-Based Popularity Baseline** and break ties deterministically, compute the Bayesian average rating for each recipe $r$:

$$\text{PopScore}(r) = \frac{v_r \cdot R_r + m \cdot C}{v_r + m}$$

Where:
* $v_r$ is the number of interactions (reviews) for recipe $r$.
* $R_r$ is the mean star rating ($0\text{--}5$) for recipe $r$.
* $C$ is the global mean rating across all recipes in the dataset.
* $m = 10$ is the minimum vote smoothing threshold.

### 2.3 Precomputed Index Structures
1. **Inverted Ingredient Index (`inverted_index.pkl`)**:
   * A Python dictionary mapping each canonical ingredient ID $i$ to a NumPy array of `int32` recipe row indices containing $i$:
     $$\text{Index}: i \mapsto \{r \in \mathcal{R} \mid i \in R_r\}$$
2. **Global IDF Lookup Table (`idf_dictionary.pkl`)**:
   * For every ingredient $i \in V$, compute and store its smooth Inverse Document Frequency across $N = |\mathcal{R}|$ total recipes:
     $$\text{IDF}(i) = \ln\left(\frac{N}{1 + \text{df}(i)}\right) + 1.0$$
     where $\text{df}(i) = |\text{Index}(i)|$ is the number of recipes containing ingredient $i$.

---

## 3. Mathematical Specification of the Solver & Baselines

Let $P = \{i_1, i_2, \dots, i_k\}$ be the user's active session pantry set, and let $R$ be the required ingredient set for a candidate recipe.

### 3.1 Step 1: Candidate Generation & Hard Constraint Pruning
1. **Candidate Union via Inverted Index**:
   Retrieve all recipes that share at least one ingredient with the session pantry $P$:
   $$\mathcal{C}_0 = \bigcup_{i \in P} \text{Index}(i)$$
2. **Hard Constraint Pruning**:
   Given user constraints $t_{\max}$ (maximum prep time), $c_{\max}$ (maximum calories), $p_{\min}$ (minimum protein PDV), and excluded allergen set $A_{\text{excl}}$, prune $\mathcal{C}_0$ using vectorized boolean masks:
   $$\mathcal{C} = \left\{ r \in \mathcal{C}_0 \;\middle|\; (\text{minutes}_r \le t_{\max}) \land (\text{calories}_r \le c_{\max}) \land (\text{protein}_r \ge p_{\min}) \land (A_r \cap A_{\text{excl}} = \emptyset) \right\}$$

### 3.2 Step 2: Proposed Set-Theoretic & IDF Scoring Engine
For every surviving candidate recipe $R \in \mathcal{C}$, compute three bounded sub-metrics in $[0, 1]$:

1. **Pantry Coverage Ratio ($S_{\text{cov}}$)**:
   Measures the fraction of the recipe's required ingredients currently available in the user's pantry:
   $$S_{\text{cov}}(P, R) = \frac{|P \cap R|}{|R|}$$

2. **Jaccard Similarity ($S_{\text{jac}}$)**:
   Penalizes recipes that utilize only a tiny fraction of a large session pantry:
   $$S_{\text{jac}}(P, R) = \frac{|P \cap R|}{|P \cup R|}$$

3. **Normalized IDF-Weighted Missing Item Score ($S_{\text{IDF}}$)**:
   Let $M = R \setminus P$ represent the set of missing ingredients required by recipe $R$. The missing item penalty is proportional to the rarity ($\text{IDF}$) of the missing items relative to the total $\text{IDF}$ weight of the recipe:
   $$\text{Penalty}_{\text{IDF}}(P, R) = \frac{\sum_{i \in (R \setminus P)} \text{IDF}(i)}{\sum_{i \in R} \text{IDF}(i)}$$
   Converting the penalty into a positive retention score in $[0, 1]$:
   $$S_{\text{IDF}}(P, R) = 1 - \text{Penalty}_{\text{IDF}}(P, R) = \frac{\sum_{i \in (P \cap R)} \text{IDF}(i)}{\sum_{i \in R} \text{IDF}(i)}$$
   *Interpretation*: Missing a low-$\text{IDF}$ pantry staple (e.g., salt, water, vegetable oil) incurs a minimal penalty, whereas missing a high-$\text{IDF}$ primary or specialty ingredient (e.g., saffron, duck breast) sharply reduces $S_{\text{IDF}}(P, R)$.

4. **Unified Pantry Match Score ($0\text{--}100\%$)**:
   Combine the three terms using convex weights $\alpha, \beta, \gamma \in [0, 1]$ such that $\alpha + \beta + \gamma = 1$ (default configuration: $\alpha = 0.35$, $\beta = 0.15$, $\gamma = 0.50$):
   $$\text{MatchScore}(P, R) = 100 \times \left( \alpha S_{\text{cov}}(P, R) + \beta S_{\text{jac}}(P, R) + \gamma S_{\text{IDF}}(P, R) \right)$$
   Ties in $\text{MatchScore}(P, R)$ are broken deterministically using $\text{PopScore}(R)$.

### 3.3 Step 3: Baseline Comparative Models
To benchmark the proposed solver, the backend implements three selectable baselines over the same hard-constrained candidate set $\mathcal{C}$:
1. **Baseline 1 — Standard TF-IDF + Cosine Similarity**:
   Represents $P$ and $R$ as L2-normalized TF-IDF vectors $\mathbf{v}_P, \mathbf{v}_R \in \mathbb{R}^{|V|}$ and ranks by:
   $$\text{Score}_{\text{Cosine}}(P, R) = 100 \times \frac{\mathbf{v}_P \cdot \mathbf{v}_R}{\|\mathbf{v}_P\|_2 \|\mathbf{v}_R\|_2}$$
2. **Baseline 2 — Unweighted Jaccard Similarity**:
   Ranks candidates purely by symmetric overlap without IDF weighting or asymmetric recipe coverage:
   $$\text{Score}_{\text{Jaccard}}(P, R) = 100 \times \frac{|P \cap R|}{|P \cup R|}$$
3. **Baseline 3 — Interaction-Based Popularity Filtering**:
   Filters $\mathcal{C}$ to recipes having at least one pantry overlap ($|P \cap R| \ge 1$) and ranks strictly by normalized historical popularity $\text{PopScore}(R)$.

---

## 4. Deterministic Ledger-Based Explanation Engine

Every recommended recipe includes an itemized **Ingredient & Constraint Ledger** generated deterministically by `backend/app/engine/explainer.py`.

### 4.1 Missing Ingredient Rarity Tier Classification
Let $Q_{33}$ and $Q_{66}$ be the $33\text{rd}$ and $66\text{th}$ percentiles of $\text{IDF}$ values across the vocabulary $V$. Each missing ingredient $i \in (R \setminus P)$ is classified into an interpretable tier:
* **Common Staple** ($\text{IDF}(i) \le Q_{33}$): Low impact on score.
* **Standard Ingredient** ($Q_{33} < \text{IDF}(i) \le Q_{66}$): Moderate impact on score.
* **Specialty / Key Ingredient** ($\text{IDF}(i) > Q_{66}$): High impact on score.

### 4.2 Individual Ingredient Penalty Attribution
For each missing item $i \in (R \setminus P)$, compute its exact percentage point deduction from the $100\%$ maximum score:
$$\Delta \text{Score}(i) = -100 \times \left( \frac{\alpha}{|R|} + \gamma \frac{\text{IDF}(i)}{\sum_{j \in R} \text{IDF}(j)} \right)$$

### 4.3 Deterministic Natural-Language Summary Template
```text
"{match_score:.1f}% Match: You have {matched_count} of {total_count} required ingredients ({coverage_pct:.0f}% coverage). 
Missing {missing_count} item(s): {missing_summary_list}. 
Verified Constraints: Prep time {minutes}m <= {max_minutes}m limit | {calories} kcal <= {max_calories} kcal limit | Zero excluded allergens."
```

---

## 5. Backend REST API Specification (FastAPI)

The backend runs on port `8000` and exposes four primary endpoints.

### 5.1 `GET /api/v1/health`
Returns server status, loaded recipe count, and index readiness.

### 5.2 `GET /api/v1/ingredients/autocomplete`
* **Query Parameters**: `q` (string, min length $1$), `limit` (int, default $15$).
* **Response (`200 OK`)**:
```json
{
  "query": "tom",
  "results": [
    { "id": 104, "name": "tomato", "recipe_count": 41250, "idf": 2.71, "tier": "Common Staple" },
    { "id": 892, "name": "tomato paste", "recipe_count": 14820, "idf": 3.74, "tier": "Standard Ingredient" },
    { "id": 2319, "name": "sun-dried tomato", "recipe_count": 3110, "idf": 5.30, "tier": "Specialty Ingredient" }
  ]
}
```

### 5.3 `POST /api/v1/recommend`
Executes candidate generation, hard constraint filtering, scoring, and ledger generation.

* **Request Payload**:
```json
{
  "pantry": ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"],
  "constraints": {
    "max_minutes": 40,
    "max_calories": 550.0,
    "min_protein_pdv": 20.0,
    "exclude_allergens": ["dairy", "nuts"]
  },
  "algorithm": "proposed_idf_solver",
  "weights": {
    "alpha_coverage": 0.35,
    "beta_jaccard": 0.15,
    "gamma_idf": 0.50
  },
  "top_k": 10
}
```

* **Response Payload (`200 OK`)**:
```json
{
  "metadata": {
    "algorithm_used": "proposed_idf_solver",
    "total_candidates_indexed": 68420,
    "candidates_after_constraints": 19340,
    "execution_time_ms": 18.4
  },
  "recommendations": [
    {
      "recipe_id": 142890,
      "name": "Pan-Seared Lemon Garlic Chicken",
      "minutes": 25,
      "match_score": 88.4,
      "score_breakdown": {
        "coverage_ratio": 0.857,
        "jaccard_similarity": 0.857,
        "idf_retention_score": 0.912,
        "popularity_bayesian": 4.62
      },
      "nutrition": {
        "calories": 380.0,
        "total_fat_pdv": 18.0,
        "sugar_pdv": 2.0,
        "sodium_pdv": 14.0,
        "protein_pdv": 64.0,
        "saturated_fat_pdv": 12.0,
        "carbs_pdv": 3.0
      },
      "ledger": {
        "summary_text": "88.4% Match: You have 6 of 7 required ingredients (86% coverage). Missing 1 item: fresh parsley (-5.9% penalty). Verified Constraints: 25m <= 40m | 380 kcal <= 550 kcal | Dairy-Free, Nut-Free.",
        "matched_ingredients": [
          { "name": "chicken breast", "idf": 3.12 },
          { "name": "garlic", "idf": 1.98 },
          { "name": "olive oil", "idf": 1.85 },
          { "name": "lemon juice", "idf": 2.64 },
          { "name": "salt", "idf": 1.42 },
          { "name": "black pepper", "idf": 1.76 }
        ],
        "missing_ingredients": [
          {
            "name": "fresh parsley",
            "idf": 2.89,
            "tier": "Common Staple",
            "score_penalty_pct": -5.9
          }
        ],
        "constraint_checks": [
          { "constraint": "Prep Time", "actual": "25 mins", "limit": "<= 40 mins", "passed": true },
          { "constraint": "Calories", "actual": "380 kcal", "limit": "<= 550 kcal", "passed": true },
          { "constraint": "Protein PDV", "actual": "64% PDV", "limit": ">= 20% PDV", "passed": true },
          { "constraint": "Allergens", "actual": "None", "limit": "Excludes: dairy, nuts", "passed": true }
        ]
      },
      "steps": [
        "Season chicken breast with salt and black pepper.",
        "Heat olive oil in a skillet over medium-high heat and sear chicken for 6 minutes per side.",
        "Add minced garlic and lemon juice to the pan, garnish with fresh parsley, and serve."
      ]
    }
  ]
}
```

### 5.4 `GET /api/v1/evaluation/summary`
Returns the precomputed offline evaluation metrics (`evaluation_report.json`) comparing the Proposed IDF Solver against the three baselines across $1,000$ simulated sessions.

---

## 6. Decoupled Frontend Architecture (React + TypeScript)

The frontend is a standalone Vite + React + TypeScript application styled with Tailwind CSS. It never accesses raw data files; all state updates trigger asynchronous calls to the FastAPI backend.

### 6.1 Component Breakdown
1. **`PantryBuilder.tsx`**:
   * Debounced search input ($200\text{ ms}$) querying `GET /api/v1/ingredients/autocomplete`.
   * Displays active session pantry items as removable chips, grouped into quick-add staple buttons (e.g., *"Add Basic Staples: Salt, Pepper, Oil, Onion, Garlic"*) and custom ingredients.
2. **`ConstraintPanel.tsx`**:
   * Interactive range sliders for `max_minutes` ($10\text{--}180\text{ mins}$), `max_calories` ($100\text{--}1500\text{ kcal}$), and `min_protein_pdv` ($0\text{--}100\%$).
   * Multi-select toggle pills for allergen exclusions (`Dairy`, `Gluten`, `Nuts`, `Eggs`, `Shellfish`, `Soy`).
   * **Algorithm Selector Dropdown**: Allows live switching between `Proposed IDF Solver`, `TF-IDF Cosine Baseline`, `Unweighted Jaccard Baseline`, and `Popularity Baseline`.
   * **Advanced Weight Tuner (Collapsible)**: Sliders for $\alpha$, $\beta$, and $\gamma$ that auto-normalize to sum to $1.0$.
3. **`RecipeCard.tsx` & `ReceiptLedger.tsx`**:
   * Displays the recipe header, prep time badge, calorie badge, and color-coded **Pantry Match Score** gauge.
   * Clicking **"View Ingredient Receipt Ledger"** expands a structured receipt showing:
     * **Matched Pantry Items** (green checkmarks with IDF weight).
     * **Missing Shopping List Items** (amber/red badges showing rarity tier and exact $-\Delta\%$ score deduction).
     * **Hard Constraint Verification Stamp** (table verifying every active limit).
4. **`EvalDashboard.tsx`**:
   * Fetches `/api/v1/evaluation/summary` and renders bar charts comparing $\text{Hit}@5$, $\text{Hit}@10$, $\text{MRR}$, and **Average Missing Ingredients** across all four algorithms.

---

## 7. Offline Simulation & Evaluation Harness

Because `RAW_interactions.csv` logs historical user-recipe ratings rather than explicit user pantry snapshots, `backend/scripts/run_evaluation.py` implements a reproducible **Leave-One-Out Synthetic Pantry Simulation Protocol**.

### 7.1 Synthetic Session Generation Protocol
1. Filter `RAW_interactions.csv` to users who have rated at least $5$ distinct recipes with a $5$-star rating.
2. Sample $M = 1,000$ test sessions. For each session $s$:
   * Randomly select one $5$-star rated recipe as the held-out ground-truth target recipe $R_{\text{target}}$.
   * Select $2$ other recipes rated positively by the same user ($R_{\text{hist}, 1}, R_{\text{hist}, 2}$) to represent background pantry items.
   * Randomly retain a fraction $\rho \in \{0.70, 0.85\}$ of the ingredients in $R_{\text{target}}$ (preferentially dropping $1\text{--}2$ low-to-medium IDF items to simulate a realistic home cook missing a couple of ingredients).
   * Construct the simulated session pantry:
     $$P_s = \text{Sample}_{\rho}(R_{\text{target}}) \cup R_{\text{hist}, 1} \cup R_{\text{hist}, 2}$$
   * Set session constraints $t_{\max}$ and $c_{\max}$ to the $90\text{th}$ percentile of that user's historical recipes (guaranteeing $R_{\text{target}}$ satisfies the constraints).

### 7.2 Evaluation Metrics
Run the Proposed Solver and the three Baselines on each session $(P_s, \text{Constraints}_s)$ to produce a ranked top-$K$ list ($K \in \{5, 10\}$) and compute:

1. **Hit Rate at $K$ ($\text{Hit}@K$)**:
   $$\text{Hit}@K = \frac{1}{M} \sum_{s=1}^{M} \mathbb{I}\left( \text{rank}_s(R_{\text{target}}) \le K \right)$$
2. **Mean Reciprocal Rank ($\text{MRR}$)**:
   $$\text{MRR} = \frac{1}{M} \sum_{s=1}^{M} \frac{1}{\text{rank}_s(R_{\text{target}})}$$
3. **Mean Missing Ingredient Count at Top-$K$ ($\text{MMIC}@K$)**:
   Measures practical cookability by averaging the number of missing ingredients across the top $K$ recommended recipes:
   $$\text{MMIC}@K = \frac{1}{M \cdot K} \sum_{s=1}^{M} \sum_{k=1}^{K} |R_{s, k} \setminus P_s|$$
4. **Constraint Verification Rate ($\text{CVR}$)**:
   The percentage of recommended recipes in the top-$K$ that strictly obey all active time, calorie, and allergen boundaries (must equal $100.0\%$ for the solver).

---

## 8. Work Breakdown & 6-Week Implementation Schedule

### 8.1 Role Assignments Across the 4-Member Team
| Team Member | Roll Number | Primary Module Ownership | Key Deliverables |
| :--- | :--- | :--- | :--- |
| **Syed Ashhad Hassan** | **Data Engineering & Inverted Indexing** | `build_artifacts.py`, ingredient canonicalization, allergen tagging, `inverted_index.pkl`, `idf_dictionary.pkl`. |
| **Saad Shakeel** | **Core Solver, Baselines & Offline Evaluation** | `scorer.py` (IDF Solver + TF-IDF, Jaccard, Popularity baselines), `run_evaluation.py`, benchmark tables & plots. |
| **Muhammad Bilal** | **FastAPI Backend & Explanation Engine** | `main.py`, `schemas.py`, `explainer.py` (deterministic receipt ledger), REST endpoints, CORS, API testing. |
| **Meeran Uz Zaman** | **React/TypeScript Frontend UI & UX** | Standalone `/frontend` app, Pantry Builder, Constraint Sliders, Visual Receipt Ledger modal, Evaluation Dashboard. |

### 8.2 Milestone Timeline
* **Week 1 — Data Pipeline & Vocabulary Freeze**:
  * Parse `RAW_recipes.csv` and `RAW_interactions.csv`.
  * Finalize canonical ingredient vocabulary (`ingredient_vocab.json`) and freeze the JSON contract between `/backend` and `/frontend`.
* **Week 2 — Indexing & Core Solver Implementation**:
  * Serialize the Inverted Index and IDF lookup dictionary.
  * Implement vectorized candidate pruning and the Set-Theoretic + IDF scoring engine in Python.
* **Week 3 — Baselines & Deterministic Explanation Engine**:
  * Implement TF-IDF Cosine, Unweighted Jaccard, and Bayesian Popularity baselines.
  * Build the `explainer.py` module generating itemized ingredient penalties and constraint verification receipts.
* **Week 4 — FastAPI Backend & React Frontend Scaffolding**:
  * Expose `/api/v1/recommend`, `/api/v1/ingredients/autocomplete`, and `/api/v1/evaluation/summary` in FastAPI.
  * Build the React sidebar (Pantry + Constraints) and connect it to the live FastAPI server.
* **Week 5 — Offline Simulation Harness & Visual Ledger UI**:
  * Execute the $1,000$-session Leave-One-Out simulation (`run_evaluation.py`) and export `evaluation_report.json`.
  * Complete the Frontend Receipt Ledger component and the Evaluation Dashboard charts.
* **Week 6 — Integration Testing, Dockerization & Final Report**:
  * Package `/backend` and `/frontend` with `docker-compose.yml` for one-command deployment.
  * Conduct latency profiling (target $< 50\text{ ms}$ per query) and finalize project documentation.
