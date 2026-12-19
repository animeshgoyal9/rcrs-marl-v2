FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch (no GPU needed anywhere in this project).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Smoke training run (override CMD for real training).
CMD ["python", "train.py", "--set", "train.total_steps=20000"]
