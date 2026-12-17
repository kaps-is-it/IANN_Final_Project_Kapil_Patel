FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit .streamlit
COPY app.py grain.py ./
COPY results results
ENV PORT=8080
CMD ["sh","-c","exec streamlit run app.py --server.address=0.0.0.0 --server.headless=true --server.port=$PORT"]
