import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# Reuse the same cleaning logic for simplicity in this example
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

    def objective(trial):
        param = {
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0)
        }
        model = XGBRegressor(**param, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        return rmse

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=20)
    print('Best trial:', study.best_trial.params)
