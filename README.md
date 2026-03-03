# Credit Risk ML Pipeline

Production-grade Credit Risk ML pipeline built around a **baseline LightGBM model** defined in `notebooks/test.ipynb`. All preprocessing (encoders, scaler, feature order) and model hyperparameters are fixed by that notebook; training, inference, drift detection, and retraining use the same logic.

## Business problem

Predict **RiskScore** (regression) from applicant features. The model is used for credit decisions; preprocessing and model behavior must stay consistent across training, API, and drift checks.

## Baseline model (single source of truth)

- **Notebook:** `notebooks/test.ipynb`
- **Target:** `RiskScore`
- **Preprocessing:**
  - **Numeric** (24 cols): StandardScaler
  - **One-hot categorical** (4 cols): EmploymentStatus, MaritalStatus, HomeOwnershipStatus, LoanPurpose
  - **Ordinal categorical** (5 cols): EducationLevel, BankruptcyHistory, PreviousLoanDefaults, PaymentHistory, UtilityBillsPaymentHistory
- **Missing values:** numeric → median, categorical → mode or "Unknown"
- **Artifacts:** `one_hot_encoder.pkl`, `ordinal_encoder.pkl`, `standardscaler.pkl` (saved at project root after running the notebook)
- **Model:** LightGBM regressor (n_estimators=200, learning_rate=0.05, num_leaves=31, max_depth=6, etc.), early stopping on validation RMSE

**Do not change** column lists, encoders, or hyperparameters in the notebook without updating `src/features/preprocessing.py` and `src/models/baseline.py` to match.

## Project layout

- `src/` — data loading, preprocessing (wrapper around baseline pickles), baseline training, training with MLflow, evaluation, drift detection, controller
- `api/` — FastAPI (predict, health, drift-status), Pydantic schemas, DB logging
- `db/` — SQLite (requests, predictions, drift_metrics)
- `scripts/` — run_drift_check, run_retrain, run_pipeline, make_synthetic_drift
- `configs/config.yaml` — drift thresholds, model paths, MLflow, API
- `frontend/` — React + Tailwind, CreditForm, PredictionCard, DriftStatus
- `docker/` — Dockerfile for API, worker, frontend
- `airflow/dags/` — DAG: drift → retrain → evaluate & promote
- `.github/workflows/` — CI: lint, test, build, pipeline

## Running locally (Python only)

1. **Create env and install**
   ```bash
   python -m venv .venv && source .venv/bin/activate  # or Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   export PYTHONPATH=$PWD   # or set in IDE
   ```

2. **Prepare data**
   - Place `Loan.csv` in `dataset/Loan.csv` (34 columns including `RiskScore`).
   - Run `notebooks/test.ipynb` to fit preprocessors and train the baseline; this writes `one_hot_encoder.pkl`, `ordinal_encoder.pkl`, `standardscaler.pkl` at project root and `outputs/checkpoints/lightgbm_v0.pkl`.
   - Optionally split into `data/train.csv` and `data/otv.csv` for retraining and OTV evaluation.

3. **Initialize DB**
   ```bash
   python -c "from db.session import init_db; init_db()"
   ```

4. **Start API**
   ```bash
   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Frontend** (optional)
   ```bash
   cd frontend && npm i && npm run dev
   ```
   Set `VITE_API_BASE_URL=http://localhost:8000` in `.env` if the API is on another host.

6. **Drift and retrain**
   - Drift uses the last **100+** requests in SQLite; then a sliding **window** (default 500) is compared to baseline (`data/train.csv` or `dataset/Loan.csv`) with the **same preprocessing**.
   - Run drift only: `python scripts/run_drift_check.py`
   - Retrain (and promote if better on OTV): `python scripts/run_retrain.py`
   - Full pipeline (drift → decide → retrain → promote): `python scripts/run_pipeline.py`

## Docker and docker-compose

- Build and run:
  ```bash
  docker-compose up --build
  ```
- API: http://localhost:8000  
- Frontend: http://localhost:3000  
- Volumes: `./data`, `./outputs`, `./db`, `./configs`, `./dataset` (and `./mlruns` for worker).

Ensure preprocessor pickles and `outputs/checkpoints/lightgbm_v0.pkl` exist (e.g. by running the notebook or mounting them) so the API can load the model.

## Sliding-window drift

- After the **first 100** stored requests, the drift job uses a rolling window (config: `drift.window_size`, default 500).
- For each run it loads the latest window from SQLite (request payloads), applies **the same preprocessing** as training, and computes PSI vs baseline.
- It writes one row to `drift_metrics` (max_psi, severity: no_drift / moderate_drift / significant_drift).
- Threshold and “confirmations” are in `configs/config.yaml` (`drift.psi_threshold`, `drift.window_confirmations`).

## Simulating drift

To test drift and retrain logic with synthetic drift:

```bash
python scripts/make_synthetic_drift.py --input data/train.csv --output data/live_unlabeled.csv --shift-mean 0.5 --n-rows 200
```

Then run drift (and optionally retrain) using that data or by feeding it into the API to populate the request window.

## Demo: end-to-end sliding-window drift

Use this flow to simulate online traffic, run drift, and trigger retraining if PSI is significant.

1. **Start the API**
   ```bash
   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Generate drifted live data** (if you haven't already)
   ```bash
   python scripts/make_synthetic_drift.py --input data/train.csv --output data/live_unlabeled.csv --shift-mean 0.5 --n-rows 200
   ```

3. **Populate the request window** (sends >100 requests to `/predict`)
   ```bash
   python scripts/fill_request_window.py --api-url http://localhost:8000/predict --n-requests 120
   ```

4. **Run the pipeline** (drift → decide → retrain if needed)
   ```bash
   python scripts/run_pipeline.py
   ```
   The drift summary is written to `outputs/sliding_window_drift.json`. If `max_psi` is above the threshold in `configs/config.yaml`, retraining is triggered automatically.

## Airflow DAG

- **Sliding-window DAG:** `credit_risk_sliding_window`.
  - Tasks: `fill_request_window` → `run_pipeline`.
  - Uses `CREDIT_RISK_PROJECT_ROOT` (default `/opt/credit_risk`) and sets `PYTHONPATH` for imports.
- **Legacy pipeline DAG:** `credit_risk_pipeline`.
  - Tasks: `check_drift` → `decide_retrain` → `retrain_model` → `evaluate_and_promote`.
- Set `CREDIT_RISK_PROJECT_ROOT` to the path where the repo is mounted (e.g. `/opt/credit_risk`). Paths and config come from `config.yaml` and env.

## GitHub Actions

- On push/PR: lint (flake8, black), tests (pytest), Docker build (API, worker, frontend).
- On push to `main` or on schedule: run pipeline (drift → retrain) in the workflow (optional; may require data/artifacts in the runner or skip if not present).

## Config (`configs/config.yaml`)

- **model:** target_col, random_state, test_size, improvement_margin, lgb params, checkpoint paths.
- **drift:** psi_threshold, window_size, min_samples_before_drift, window_confirmations, critical_features.
- **paths:** train_csv, otv_csv, live_unlabeled_csv, loan_csv, preprocessors_dir.
- **mlflow:** experiment_name, model_name, tracking_uri.
- **api:** host, port.
- **db:** url (default SQLite).

All training, inference, and drift use the **same preprocessing** and **same feature order** as `notebooks/test.ipynb`.
