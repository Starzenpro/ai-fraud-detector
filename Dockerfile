FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directories for data and models
RUN mkdir -p data/raw data/processed data/models

# Expose ports
EXPOSE 8000 8501

# Command to run both services
CMD sh -c "uvicorn app.api.fraud_api:app --host 0.0.0.0 --port 8000 & streamlit run frontend/dashboard.py --server.port 8501 --server.address 0.0.0.0"
