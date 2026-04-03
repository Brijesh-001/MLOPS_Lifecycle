import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib

# Load dataset
df = pd.read_csv("data/mobile_data.csv")

# 🔹 Clean columns

# Price: remove comma and convert to int
df['Price'] = df['Price'].str.replace(',', '').astype(float)

# Extract numbers
df['Ram'] = df['Ram'].str.extract('(\d+)').astype(float)
df['Battery'] = df['Battery'].str.extract('(\d+)').astype(float)
df['Display'] = df['Display'].str.extract('(\d+\.?\d*)').astype(float)

# Select useful features
X = df[['Ram', 'Battery', 'Display', 'Spec_score']]
y = df['Price']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
mse = mean_squared_error(y_test, pred)

print("MSE:", mse)

# Save model
joblib.dump(model, "model/model.pkl")

print("Model trained and saved successfully!")