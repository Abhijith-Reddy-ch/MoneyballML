# MoneyballML prediction service.
#
#   python -m moneyballml.run --data data      # writes results/model.joblib and results/predictions.csv
#   docker build -t moneyballml .
#   docker run --rm -p 8000:8000 moneyballml   # then open http://localhost:8000/docs
#
# The image contains the trained model, not the Lahman data. Library versions match requirements.txt
# so the pickled model loads with the scikit-learn version it was trained with.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MONEYBALL_RESULTS=/app/results

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY moneyballml/ moneyballml/
COPY results/model.joblib results/predictions.csv results/

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status == 200 else 1)"
CMD ["uvicorn", "moneyballml.api:app", "--host", "0.0.0.0", "--port", "8000"]
