# Mobile Price Prediction (MLOps)

## Features
- Linear Regression model
- Data preprocessing
- Streamlit UI
- Docker containerization

## Run Locally
```bash
streamlit run app.py
```

## Run with Docker
```bash
docker build -t mobile-price-app .
docker run -p 8501:8501 mobile-price-app
```