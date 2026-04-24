import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import joblib

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/mobile_data.csv")

# -----------------------------
# CLEAN DATA
# -----------------------------

# Price
df['Price'] = df['Price'].str.replace(',', '').astype(float)

# Extract numeric values
df['Ram'] = df['Ram'].str.extract(r'(\d+)').astype(float)
df['Battery'] = df['Battery'].str.extract(r'(\d+)').astype(float)
df['Display'] = df['Display'].str.extract(r'(\d+\.?\d*)').astype(float)
df['Inbuilt_memory'] = df['Inbuilt_memory'].str.extract(r'(\d+)').astype(float)
df['fast_charging'] = df['fast_charging'].str.extract(r'(\d+)').astype(float)

# Fix Android version
df['Android_version'] = df['Android_version'].str.extract(r'(\d+\.?\d*)').astype(float)
df['Android_version'] = df['Android_version'].fillna(0)

# -----------------------------
# DROP UNUSED COLUMNS
# -----------------------------
df = df.drop([
    'Name',
    'No_of_sim',
    'Camera',
    'External_Memory',
    'Screen_resolution',
    'Processor',
    'Processor_name'
], axis=1)

# -----------------------------
# ENCODE CATEGORICAL DATA
# -----------------------------
df = pd.get_dummies(df, columns=['company'], drop_first=True)

# -----------------------------
# FEATURES & TARGET
# -----------------------------
X = df.drop('Price', axis=1)
y = df['Price']

# -----------------------------
# HANDLE MISSING VALUES (IMPORTANT FIX)
# -----------------------------
X = X.fillna(X.mean())

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -----------------------------
# TRAIN MODEL
# -----------------------------
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(random_state=42),
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42)
}

best_model = None
best_r2 = -float('inf')
best_name = ""

print("Evaluating Models:")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, pred)
    print(f"{name} - MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R2 Score: {r2:.4f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_name = name

print(f"\nBest Model: {best_name} with R2: {best_r2:.4f}")

# -----------------------------
# SAVE MODEL
# -----------------------------
import os
os.makedirs("saved_models", exist_ok=True)

joblib.dump(best_model, "saved_models/model.pkl")
joblib.dump(scaler, "saved_models/scaler.pkl")
joblib.dump(X.columns.tolist(), "saved_models/features.pkl")

print(f"Model ({best_name}), scaler, and features saved successfully to saved_models/!")