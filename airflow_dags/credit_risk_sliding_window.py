"""
Airflow DAG: simulate traffic -> sliding-window drift -> retrain decision.
"""
from datetime import datetime, timedelta
import os

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = os.environ.get("CREDIT_RISK_PROJECT_ROOT", "/opt/credit_risk")
SCHEDULE = os.environ.get("CREDIT_RISK_SCHEDULE", "@daily")
PYTHONPATH = PROJECT_ROOT

with DAG(
    dag_id="credit_risk_sliding_window",
    default_args={
        "owner": "ml",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
    schedule_interval=SCHEDULE,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["credit_risk", "ml"],
) as dag:
    fill_request_window = BashOperator(
        task_id="fill_request_window",
        bash_command=f"cd {PROJECT_ROOT} && PYTHONPATH={PYTHONPATH} python3 scripts/fill_request_window.py",
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
    )

    run_drift_check = BashOperator(
        task_id="run_drift_check",
        bash_command=f"cd {PROJECT_ROOT} && PYTHONPATH={PYTHONPATH} python3 scripts/run_drift_check.py",
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
    )

    run_pipeline = BashOperator(
        task_id="run_pipeline",
        bash_command=f"cd {PROJECT_ROOT} && PYTHONPATH={PYTHONPATH} python3 scripts/run_pipeline.py --skip-drift-check",
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
    )

    fill_request_window >> run_drift_check >> run_pipeline
