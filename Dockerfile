FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY api-requirements.txt .
RUN pip install --no-cache-dir -r api-requirements.txt

COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/
COPY notebooks/credit_card/model_artifacts/ ./notebooks/credit_card/model_artifacts/

EXPOSE 10000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]