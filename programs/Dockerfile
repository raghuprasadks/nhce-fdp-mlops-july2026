FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY 1_linear_regression_demo.py ./

CMD ["python", "1_linear_regression_demo.py"]
