# Mobile Price Prediction (MLOps)

## Features
- Linear Regression model
- Data preprocessing
- Streamlit UI
- Docker containerization

## How to Use This Project

### Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/mlops-linear-regression.git
cd mlops-linear-regression
```
### Run Without Docker
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Run with Docker
```bash
docker build -t mobile-price-app .
docker run -p 8501:8501 mobile-price-app
```