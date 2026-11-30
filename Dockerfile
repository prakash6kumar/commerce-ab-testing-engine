FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sql/ ./sql/
COPY src/ ./src/

CMD ["sh", "-c", "python src/generate_data.py && python src/quality_checks.py && python src/stats_engine.py && python src/segmentation_and_plots.py"]