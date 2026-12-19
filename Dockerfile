FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY corpus ./corpus
RUN mkdir -p data

EXPOSE 8003 8765

# Default: API. The MCP service overrides this in Compose/Helm.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
