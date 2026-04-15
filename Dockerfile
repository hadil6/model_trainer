FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install DataFlow from local source
COPY DataFlow/ ./DataFlow/
RUN pip install --no-cache-dir -e ./DataFlow

# Pre-download EasyOCR models so no network call is needed at runtime
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)" \
    || echo "EasyOCR model pre-download failed — will retry at runtime"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
