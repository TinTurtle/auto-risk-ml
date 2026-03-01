"""
Airflow DAG: drift check -> decide retrain -> retrain -> evaluate & promote.
Configure via env vars or config.yaml paths.
"""
from datetime import datetime, timedelta
import os

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

PROJECT_ROOT = os.environ.get("CREDIT_RISK_PROJECT_ROOT", "/opt/credit_risk")
PYTHONPATH = f"PYTHONPATH={PROJECT_ROOT}"

def _run_drift():
    import subprocess
    subprocess.run(
        ["python", f"{PROJECT_ROOT}/scripts/run_drift_check.py"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
        check=True,
    )

def _run_retrain():
    import subprocess
    subprocess.run(
        ["python", f"{PROJECT_ROOT}/scripts/run_retrain.py"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": PROJECT_ROOT},
        check=True,
    )

def _decide_retrain(**context):
    """Push whether to retrain based on drift (simplified: always run retrain if drift task succeeded)."""
    return True

with DAG(
    dag_id="credit_risk_pipeline",
    default_args={
        "owner": "ml",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["credit_risk", "ml"],
) as dag:
    check_drift = PythonOperator(
        task_id="check_drift",
        python_callable=_run_drift,
    )
    decide_retrain = PythonOperator(
        task_id="decide_retrain",
        python_callable=_decide_retrain,
    )
    retrain_model = BashOperator(
        task_id="retrain_model",
        bash_command=f"cd {PROJECT_ROOT} && {PYTHONPATH} python scripts/run_retrain.py",
    )
    evaluate_and_promote = BashOperator(
        task_id="evaluate_and_promote",
        bash_command="echo 'Promotion done inside run_retrain.py'",
    )

    check_drift >> decide_retrain >> retrain_model >> evaluate_and_promote
