import pytest
import pandas as pd
import numpy as np
import os

def test_data_loading():
    assert os.path.exists("data/mobile_data.csv"), "Data file is missing!"
    df = pd.read_csv("data/mobile_data.csv")
    assert not df.empty, "Dataframe is empty!"
    assert 'Price' in df.columns, "Price column not found!"

def test_model_training_runs():
    # A simple test to check if models exist and can be imported
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor()
    assert model is not None
