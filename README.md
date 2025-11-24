# Recommender System - Retrieval + Ranking Demo

Quickstart:
1. Create venv and install:
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt

2. Train retrieval:
   python src/retrieval/train_retrieval.py

3. Build FAISS:
   python src/retrieval/build_faiss.py

4. Serve:
   python -m uvicorn src.serve.api:app --host 127.0.0.1 --port 8000 --reload --app-dir .

5. Generate ranking data:
   python src/ranking/build_dataset.py

6. Train ranker:
   python src/ranking/train_ranker.py

Docs: open http://localhost:8000/docs after running serve.
