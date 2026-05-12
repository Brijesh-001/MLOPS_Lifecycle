# PricePulse AI – End-to-End Mobile Price Prediction MLOps Pipeline

This repository hosts a comprehensive Python MLOps pipeline designed to predict mobile phone prices based on hardware specifications and brand metadata. It covers the entire lifecycle of a production-grade machine learning product: automated model search, experiment tracking, interactive serving, containerization, and Continuous Integration/Continuous Deployment (CI/CD).

## 1. Project Goal and Origin
The core dataset comprises various mobile phone specifications including RAM, Battery capacity, Display size, Inbuilt Memory, Android version, and specific rating/spec scores. Building predictive models on this kind of feature-rich hardware dataset requires careful categorical encoding, scaling, and handling of missing features to prevent bias or overfitting.

The objective of this pipeline is to rigorously evaluate five distinct algorithm paradigms, record metrics securely through an automated MLflow pipeline, and serve the winning model via an interactive Streamlit UI microservice.

## 2. Architecture Overview
The pipeline executes a highly automated machine learning workflow categorized into the following distinct functional layers:

### A. AutoML Search (Optuna)
Implemented in `automl_search.py`, this layer utilizes the Optuna optimization framework to conduct a Bayesian grid-search. By simulating various hyperparameter permutations, it autonomously discovers the most statistically significant hyperparameters (such as max depth, learning rate, and estimators for XGBoost) that minimize the Root Mean Squared Error (RMSE) against a hold-out test set.

### B. Training & Experiment Tracking (MLflow)
Implemented in `mlflow_pipeline.py`. Once the data is processed, this script sequentially trains the dataset across five distinct models. It invokes local MLflow instances to persist rigorous tracking:
- Training context and architecture footprints.
- Raw evaluation metrics (R2 Score, Root Mean Squared Error, Mean Squared Error).
- Serialized binary files for the exact scaler models and forecast models built.
The pipeline automatically provisions model metadata allowing seamless comparative analysis.

### C. Model Serving (Streamlit)
Implemented in `serve/app.py`. A dynamic interactive user interface layer built utilizing the Streamlit framework. Upon initialization, the server loads the best trained serialized binaries (`model.pkl`, `scaler.pkl`, `features.pkl`) into memory and provides an intuitive web interface:
- Captures user-defined hardware specifications via sliders and select boxes.
- Processes the inputs precisely matching the training normalization schemas.
- Outputs real-time price predictions directly to the user.
- Offers rich interactive Plotly visualizations analyzing underlying data trends (e.g., RAM vs. Price, Battery vs. Price).

### D. Containerization (Docker)
Implemented in `serve/Dockerfile` and `docker-compose.yml`. A highly optimized Linux container definition utilized to guarantee cross-environment compatibility. It uses a lightweight `python:3.10-slim` image, caches dependencies efficiently, and exposes the Streamlit web service securely, abstracting away any host environment inconsistencies.

## 3. Models and Performance Evaluation
The dataset is evaluated against five diverse supervised learning models. The data undergoes careful null-imputation and StandardScaler normalization prior to a 80/20 train-test split.

**RandomForest (Winner)**
- Achieved the highest accuracy globally with an R2 Score of `0.8770` and RMSE of `10531`.
- It excels largely because it handles non-linear relationships well without being overly sensitive to outliers in specification clusters.

**XGBoost (First Runner-up)**
- Extreme Gradient Boosting framework.
- Extremely close to RandomForest performance metrics (R2: `0.8688`, RMSE: `10877`). Offers deeper tuning potentials explored within the AutoML layer.

**GradientBoosting**
- Standard Gradient Boosting implementation.
- Solid performance yielding an R2 of `0.8650` and RMSE of `11030`, acting as a highly reliable boosting baseline.

**DecisionTree**
- A single unbagged tree model.
- Exhibited higher variance and propensity to overfit isolated specs, resulting in a lower R2 of `0.7889` and RMSE of `13795`.

**LinearRegression**
- The foundational statistical approach.
- Underperformed the ensemble methods significantly (R2: `0.5532`, RMSE: `20070`), highlighting that the relationship between mobile specifications and market pricing is highly non-linear.

## 4. CI/CD Workflows (GitHub Actions)
This repository includes automation definition YAML configurations required for production GitHub Action clusters to operate natively.

**Continuous Integration** (`.github/workflows/ci.yml`)
Actuated upon branch submissions or pull requests to main, allocating virtual machines to:
- Construct identical Python virtual ecosystems.
- Formally scan syntax standardizations leveraging `flake8`.
- Assert deterministic pipeline validity against isolated logic via the `pytest` behavioral testing framework defined in `tests/test_pipeline.py`.
- Trigger the Docker image building processes leveraging caching strategies to publish the immutable images directly to container registries.

**Continuous Deployment** (`.github/workflows/cd.yml`)
Actuated natively via publishing manual Git tag versions spanning releases. This seamlessly deploys external service interactions:
- Authenticates with cloud providers (e.g., Azure Container Instances).
- Pulls isolated production-tested images.
- Provisions isolated URL endpoints, initiates the container, and exposes the Streamlit application seamlessly without downtime.

## 5. Executing the Project Locally
To clone, train, evaluate, and construct the application on local machines, please follow the below sequential workflows.

### A. Environment Provisioning
Isolate global variables and download exact framework requirements.
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### B. Complete Local Pipeline Actuation
Execute the baseline model evaluation or the full tracked MLflow pipeline.
```bash
# Run baseline model evaluation (saves best model to saved_models/)
python train.py

# Or run the MLflow tracked pipeline
python mlflow_pipeline.py

# Optional: Run AutoML hyperparameter search
python automl_search.py
```

### C. MLflow Diagnostics
Initiate the background tracking interfaces to visualize training runs.
```bash
mlflow ui --host 0.0.0.0 --port 5000
```
Navigate your browser directly to `http://localhost:5000`.

### D. Initialize the Streamlit App (Without Docker)
Run the application natively using your local Python environment.
```bash
streamlit run serve/app.py
```
Navigate to `http://localhost:8501` to use the price predictor.

### E. Initialize the App (With Docker)
Run local tests across the specific Docker build structures ensuring image construction capabilities function seamlessly via the composed definitions.
```bash
docker-compose up --build
```
Navigate to `http://localhost:8501` to access the containerized application.

## 6. Full Repository Structure Overview
```text
├── .github/workflows/
│   ├── ci.yml            # CI Pipeline configuration
│   ├── cd.yml            # CD Pipeline configuration
├── serve/
│   ├── app.py            # Primary interactive Streamlit application definitions
│   ├── Dockerfile        # Cross-platform operating system build instruction configuration 
├── tests/
│   ├── test_pipeline.py  # Validation testing mapping file constraints
├── saved_models/         # Internal storage for exported algorithmic binary definitions 
├── data/                 # Directory holding mobile_data.csv
├── automl_search.py      # Optuna grid search definition variables and script executions 
├── mlflow_pipeline.py    # Training definition structures tracking internal execution footprints
├── train.py              # Baseline local evaluation script finding and saving the best model
├── docker-compose.yml    # Development integration framework executing localized instances bounds
├── Jenkinsfile           # Placeholder configuration supporting self-hosted deployment alternatives
├── terraform/            # Placeholder configuration structures mapping cloud platform provisioning 
├── .flake8               # Linter specific exclusion configurations defining execution formatting
└── requirements.txt      # Master list representing specific execution package versions required
```
