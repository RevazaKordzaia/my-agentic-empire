FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "psycopg[binary]>=3.1"
COPY . .
EXPOSE 8000
# Override the module per service: agentops.api:app (8000) or ragka.api:app (8001)
CMD ["uvicorn", "agentops.api:app", "--host", "0.0.0.0", "--port", "8000"]
