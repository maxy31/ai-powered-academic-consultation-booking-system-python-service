FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_ml.txt requirements_ml.txt
RUN pip install --no-cache-dir -r requirements_ml.txt

COPY . /app/ml

ARG TRAIN=0
RUN if [ "$TRAIN" = "1" ]; then python ml/data_gen.py && python ml/train_model.py; fi

EXPOSE 8001
CMD ["uvicorn","ml.score_service:app","--host","0.0.0.0","--port","8001"]