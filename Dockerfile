# Reproducible runtime for the pipeline (CLI, tests, or as an Airflow worker image base).
FROM python:3.12-slim

# unar: extracts the RAR archives of the Ozkaya dataset
RUN apt-get update && apt-get install -y --no-install-recommends unar \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config ./config
COPY sql ./sql
COPY src ./src
COPY tests ./tests
ENV PYTHONPATH=/app/src

# default: run the test suite; override with e.g.
#   docker run -v $PWD/data:/app/data ep-mocap python -m ep_mocap.pipeline
CMD ["python", "-m", "pytest", "tests", "-q"]
