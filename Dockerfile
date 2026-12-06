FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY app.py train.py checkpoint.json ./
RUN python -c "from app import load_trained; load_trained()"
ENV HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
