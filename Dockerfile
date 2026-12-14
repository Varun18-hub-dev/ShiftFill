FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SHIFTFILL_DB=/app/data/shiftfill.db
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ${APP_MODULE:-shiftfill.liveweb:app} --host 0.0.0.0 --port ${PORT:-8000}"]
