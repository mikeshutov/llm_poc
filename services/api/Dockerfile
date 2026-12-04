FROM python:3.12-slim

WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend

CMD ["uvicorn", "api.server:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8090"]
