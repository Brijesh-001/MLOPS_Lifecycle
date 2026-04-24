import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import mlflow
import mlflow.sklearn
import mlflow.xgboost

def load_and_clean_data():
    df = pd.read_csv("data/mobile_data.csv")
    df['Price'] = df['Price'].str.replace(',', '').astype(float)
    df['Ram'] = df['Ram'].str.extract(r'(\d+)').astype(float)
    df['Battery'] = df['Battery'].str.extract(r'(\d+)').astype(float)
    df['Display'] = df['Display'].str.extract(r'(\d+\.?\d*)').astype(float)
    df['Inbuilt_memory'] = df['Inbuilt_memory'].str.extract(r'(\d+)').astype(float)
    df['fast_charging'] = df['fast_charging'].str.extract(r'(\d+)').astype(float)
    df['Android_version'] = df['Android_version'].str.extract(r'(\d+\.?\d*)').astype(float)
    df['Android_version'] = df['Android_version'].fillna(0)
    df = df.drop(['Name', 'No_of_sim', 'Camera', 'External_Memory', 'Screen_resolution', 'Processor', 'Processor_name'], axis=1)
    df = pd.get_dummies(df, columns=['company'], drop_first=True)
    X = df.drop('Price', axis=1)
    y = df['Price']
    X = X.fillna(X.mean())
    return X, y

if __name__ == "__main__":
    X, y = load_and_clean_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(random_state=42),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": XGBRegressor(random_state=42)
    }

    mlflow.set_experiment("mobile_price_prediction")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test, pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, pred)
            
            mlflow.log_metric("mse", mse)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)
            
            if name == "XGBoost":
                mlflow.xgboost.log_model(model, "model")
            else:
                mlflow.sklearn.log_model(model, "model")
                
            print(f"Logged {name} to MLflow. R2: {r2:.4f}")
