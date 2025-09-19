import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from joblib import dump
import os

# Load CSV
df = pd.read_csv("house_data.csv").dropna()

# Features & Target
X = df[['area_type','availability','size_sqft','balcony','location']]
y = df['price']

# Preprocessing
categorical = ['area_type','availability','location']
numeric = ['size_sqft','balcony']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
    ('num', StandardScaler(), numeric)
])

# Pipeline
pipeline = Pipeline([
    ('preproc', preprocessor),
    ('model', LinearRegression())
])

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Save model
os.makedirs("models", exist_ok=True)
dump(pipeline, "models/model.joblib")
print("✅ Model trained and saved -> models/model.joblib")
