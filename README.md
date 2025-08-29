# OCR Service (Flask)

This repository contains a Flask-based OCR/timetable parser service that accepts image uploads via HTTP and returns parsed timetable JSON. The service parses images in-memory (no disk save) so uploads won't be persisted by default.

Files:
- `app.py` - Flask app exposing `/parse-timetable` (POST multipart/form-data, file field `file`).
- `parser_function.py` - Image parsing logic using OpenCV. Supports both file-path and in-memory bytes input.
- `requirements.txt` - Python dependencies.

Quick start (local, without Docker):
1. Create and activate a Python 3.10+ virtualenv.
2. Install requirements:

```powershell
pip install -r requirements.txt
```

3. Run the Flask app (development):

```powershell
set FLASK_APP=app.py
flask run --host=0.0.0.0 --port=5001
```

Example curl upload:

```bash
curl -X POST -F "file=@/path/to/timetable.jpg" http://localhost:5001/parse-timetable
```

The endpoint returns JSON: { "slots": [ ... ] } where each slot is a dict with fields like `day`, `start_time`, `end_time`, `grid_index`, `num_slots`.

Docker (recommended for production-like environment):

1. Build image:

```powershell
docker build -t ocr_service:latest .
```

2. Run container:

```powershell
docker run -p 5001:5001 ocr_service:latest
```

Or use docker-compose:

```powershell
docker compose up --build
```

Spring Boot and DB integration examples are in `spring_example.md`.
