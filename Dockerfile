FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --upgrade pip && \
    pip install --default-timeout=1000 --retries=20 --prefer-binary -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app/streamlit_demo.py", "--server.address=0.0.0.0", "--server.port=8501"]