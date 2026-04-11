import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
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
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# EVALUATE MODEL
# -----------------------------
pred = model.predict(X_test)

mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)

print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(X.columns.tolist(), "model/features.pkl")

print("Model, scaler, and features saved successfully!")