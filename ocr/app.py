from flask import Flask, jsonify, request
from ocr.parser_function import (
    parse_timetable_from_bytes,
    parse_timetable_from_image
)

app = Flask(__name__)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/parse-timetable")
def parse_timetable_api():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    img_bytes = file.read()
    if not img_bytes:
        return jsonify({"error": "Empty file"}), 400
    try:
        slots = parse_timetable_from_bytes(img_bytes)
        return jsonify({"slots": slots})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # 本地调试用，生产用 gunicorn
    app.run(host="0.0.0.0", port=5001)