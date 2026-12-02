FROM python:3.11-slim-bookworm

WORKDIR /app

COPY requirements.txt .
COPY setup.py README.md ./
COPY src ./src

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "app.py"]