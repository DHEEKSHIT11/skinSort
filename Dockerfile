FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt

COPY src ./src
COPY scripts ./scripts
COPY docs ./docs
COPY configs ./configs
COPY params.yaml ./params.yaml
COPY artifacts/phone_fusion ./artifacts/phone_fusion
COPY Streamlit_Labs ./Streamlit_Labs

EXPOSE 8080
CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8080"]
