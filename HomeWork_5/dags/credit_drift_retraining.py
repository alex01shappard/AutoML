
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

from credit_risk_mlops.drift_monitor import detect_drift


def check_drift():
    report = detect_drift()

    print("Maximum PSI:", report["max_psi"])
    print("Drift detected:", report["drift_detected"])
    print("Drifted features:", report["drifted_features"])

    return report["drift_detected"]


def choose_next_task(ti):
    drift_detected = ti.xcom_pull(task_ids="check_drift")

    if drift_detected:
        return "retrain_model"

    return "skip_retraining"


def retrain_model():
    from credit_risk_mlops.train_baseline import train_retrained

    print("Drift detected. Starting retraining.")
    train_retrained()


with DAG(
    dag_id="credit_drift_retraining",
    description="Monitor data drift and retrain CatBoost model",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "drift", "retraining"],
) as dag:

    check_drift_task = PythonOperator(
        task_id="check_drift",
        python_callable=check_drift,
    )

    branch_task = BranchPythonOperator(
        task_id="choose_next_task",
        python_callable=choose_next_task,
    )

    retrain_task = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
    )

    skip_task = EmptyOperator(
        task_id="skip_retraining",
    )

    finish_task = EmptyOperator(
        task_id="finish",
        trigger_rule="none_failed_min_one_success",
    )

    check_drift_task >> branch_task
    branch_task >> retrain_task >> finish_task
    branch_task >> skip_task >> finish_task
