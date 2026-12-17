FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY configs/ ./configs/
COPY src/ ./src/

RUN pip install --no-cache-dir --no-deps .

EXPOSE 8000

CMD ["uvicorn", "sentiment_classifier.api:app", "--host", "0.0.0.0", "--port", "8000"]
