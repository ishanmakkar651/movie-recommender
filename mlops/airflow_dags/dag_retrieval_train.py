# mlops/airflow_dags/dag_retrieval_train.py
# Minimal DAG stub for reference (requires airflow to run)
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG("retrieval_train", start_date=datetime(2023,1,1), schedule_interval="@daily", catchup=False) as dag:
    t1 = BashOperator(task_id="train_retrieval", bash_command="python /app/src/retrieval/train_retrieval.py")
