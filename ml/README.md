ML prototype (synthetic) for scoring timetable slots

Steps to run (local):

1. Create venv and install dependencies

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r ml/requirements_ml.txt
```

2. Generate synthetic training data

```cmd
python ml/data_gen.py
```

3. Train model

```cmd
python ml/train_model.py
```

4. Run scoring service

```cmd
uvicorn ml.score_service:app --host 0.0.0.0 --port 8001 --reload
```

5. Example request

```bash
curl -X POST "http://localhost:8001/score-slots" -H "Content-Type: application/json" -d "{\"studentId\":1,\"lecturerId\":1,\"candidates\":[{\"day\":\"Mon\",\"slot_index\":4,\"student_free_rate\":0.6,\"lecturer_free_rate\":0.4}]}"
```

Notes:
- This prototype uses synthetic data (data_gen.py). Replace or extend data_gen.py to pull real historical features from your DB if available.
- The model is saved to `ml/model.joblib` and loaded by the FastAPI service. If you retrain, restart the uvicorn server.
