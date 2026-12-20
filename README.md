# Zomato Order Intelligence Platform

Capstone project: an end-to-end, reproducible machine-learning system for a (fictional) food-delivery platform.
It predicts delivery time, predicts cancellation risk, segments customers, flags abnormal orders, recommends
restaurants, answers support questions from a help-centre corpus with guardrails, and serves the models through
a monitored API. All data is synthetic and produced by `data/generate_data.py` (seed 2026); no real Zomato data is used.

## Status

| Part | What | State |
|---|---|---|
| A | Data cleaning, split, audit, hypothesis tests | complete |
| B Stage 1 | Delivery-time (ETA) regression | complete |
| B Stage 2 | Cancellation-risk classifier | complete |
| B Stage 3 | PyTorch neural-network challenger | NOT done (PyTorch was not installed; no model file `cancel_mlp.pt`) |
| C | Segmentation, anomalies, recommender | complete |
| D | Support assistant | complete on the free fallback path (rule-based stub, TF-IDF retrieval, no cross-encoder) |
| E | API, gates, logging, drift, responsible AI | complete; the Docker image build was not executed on this machine (see `docs/verification_log.md`) |

## Repository layout

    README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
    data/        generate_data.py, generated files, train/test splits, oos_questions.json, human_grades.json
    src/         cleaning.py, features.py, experiments.py, report_utils.py, retrieval.py (importable code)
    scripts/     partA_*.py, partB_eta.py, partB_cancel.py, partC_customer_intelligence.py, partD_*.py, partE_*.py
    reports/     one Markdown report per part (numbers are written by the scripts)
    experiments/ experiment_log.csv (every ETA model run, one FINAL row)
    models/      eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json
    prompts/     triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
    app/         main.py (FastAPI), support.py (API retrieval), triage.py, rag.py
    guardrails/  input_guard.py, output_guard.py, harm_policy.py
    mlops/       pipeline_gates.py, monitoring.py, drift.py
    tests/       api_checks.py
    docs/        verification_log.md, model cards, decisions.md

## How to reproduce (run from the repository root)

Python 3.12 is used. Create and activate a virtual environment, then install the pinned requirements.

    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Every script reads and writes paths relative to the repository root and uses seed 42
(the data generator keeps its own seed 2026). In PowerShell set the module path once per terminal;
on macOS or Linux write `PYTHONPATH=. python ...` instead.

    $env:PYTHONPATH = "."

Run the commands in this order (each says what it prints):

    python data/generate_data.py

Prints `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` and writes the eight data files.

    python scripts/partA_clean_and_audit.py

Cleans the orders (12,400 raw rows become 11,960), splits 80/20 (9,568 train, 2,392 test), flags outliers, imputes with
training-only statistics, writes the four split files and the cleaning log. Must run before the other Part A scripts.

    python scripts/partA_merge_numpy.py

Merges restaurants and customers and prints that NumPy and pandas agree (difference far below 1e-6).

    python scripts/partA_eda_tests.py

Writes skewness, correlations, the data-quality table and four hypothesis tests (95 percent CI of mean delivery time 53.6 to 54.2 min).

    python scripts/partB_eta.py

Takes about 5 to 10 minutes. Trains and tunes the ETA models (about 45 logged runs), picks the final model by cross-validation,
evaluates the test set once (test RMSE about 4.9 min against a baseline of 14.75 min, about 67 percent better), saves `models/eta_pipeline.joblib`.

    python scripts/partB_cancel.py

Compares five approaches for cancellation risk, picks the threshold by business cost (0.11; test cost about INR 5,368 per 1,000 orders
against INR 7,318 at 0.5), explains predictions with SHAP, saves `models/cancel_pipeline.joblib` and `models/cancel_threshold.json`.

    python scripts/partC_customer_intelligence.py

Finds three customer segments, scores three anomaly detectors, and prints the recommender result (RMSE 0.996 against 1.176 for the global mean).

    python scripts/partD_build_index.py

Rebuilds the persisted ChromaDB collection (18 documents) that is not committed (`chroma_store/` is in `.gitignore`).

    python scripts/partD_support_assistant.py

Runs triage (zero-shot accuracy 0.58 with 42 invalid outputs, few-shot 0.66 with 9), the four retrievers (Hit Rate at 3 of 0.75 for dense and hybrid),
the refusal-threshold sweep (chosen 0.25), the guardrail tests and the judge evaluation. `data/human_grades.json` holds my own grades of 8 answers and is read by this script.

    python tests/api_checks.py

Runs the API checks (exit status 0) and writes the output to `docs/verification_log.md`.

    python scripts/partE_serving_and_responsible_ai.py

Runs the release gates (one passing run, one failing run), 200 simulated requests with P50/P95/P99 latency, drift tables, fairness by city,
the privacy table, human-oversight bands, model cards and decision records.

## Running the API

    $env:PYTHONPATH = "."
    uvicorn app.main:app --port 8000

Open the `/docs` page of the local server for an interactive list of endpoints:
GET `/`, GET `/health`, GET `/info`, POST `/predict/eta`, POST `/predict/cancel-risk`, POST `/support/ask`.
The models are loaded once at start-up. Both saved pipelines start with `build_features`, so training and serving
use the same feature code. Each prediction writes one JSON line (no request body, no personal data) to `logs/predictions.jsonl`,
which is listed in `.gitignore`.

## Data dictionary

Raw `orders.csv` (deliberately dirty; cleaned in Part A):

| Column | Meaning |
|---|---|
| order_id | identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in rupees; some rows stored as text such as INR 1,240 |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0 or 1 |
| delivery_time_min | target of the ETA model |
| cancelled | target of the cancellation-risk model |
| refund_issued | recorded after the order outcome (excluded from models: leakage) |

Other files: `restaurants.csv` (restaurant_id, cuisine, rating, avg_prep_min, price_tier); `customers.csv` (customer_id, city,
monthly_orders, avg_order_value_inr, promo_share, late_night_share); `interactions.csv` (user_id, restaurant_id, rating; a separate
rating panel, user_id is not the customer_id); `tickets.csv` (ticket_id, text, category); `help_center.json` (18 policy documents with doc_id and text);
`golden_set.json` (16 questions with the expected_doc_id); `anomaly_truth.csv` (order_id of the 120 injected abnormal baskets, used only for scoring).

## Free-path choices

- Python 3.12 virtual environment on Windows, CPU only, no API keys, tokens or paid services.
- Support assistant: no local language model was run. The deterministic fallbacks from the brief are used: keyword rules (and nearest worked example for the
  few-shot prompt) for triage, the top retrieved policy text returned verbatim for answers, and an overlap-based scorer for the judge.
- Embeddings: TF-IDF vectors with cosine similarity stand in for the sentence-embedding model; they are stored in a ChromaDB collection with cosine distance.
- Re-ranking: no cross-encoder was available, so the re-ranked row (d) is identical to the hybrid row (c).
- Docker: the Dockerfile and .dockerignore are committed, but the image build was not executed on this machine; the API was run locally with Uvicorn.

## Key decisions

- Leakage: `refund_issued` and `delivery_time_min` are never used for the cancellation model; `prep_time_min` is treated as the kitchen's quoted
  preparation time and `rider_load` as known at dispatch, so both are kept (reasoned in `reports/partB_eta_model.md`).
- The test set is used once for the final ETA model and once for the cancellation model at a threshold fixed beforehand on training out-of-fold predictions.
- Every report number is written by the script that computes it.
- Known limits: Stage 3 (neural network) was not done; the support assistant is a rule-based stub and misses questions that use different words from the policies.
