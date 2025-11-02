#!/usr/bin/env python3
import pandas as pd 
from sklearn.linear_model import LogisticRegression
import joblib
import numpy as np

def build_logistic_model():
    df = pd.read_csv('houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    
    price_median = y.median()
    print(f"Prix médian: {price_median:.2f}")
    
    y_binary = (y > price_median).astype(int)
    
    model = LogisticRegression(random_state=42)
    model.fit(X, y_binary)
    
    # Sauvegarder le modèle
    joblib.dump(model, "logistic_regression.joblib")
    
    print(f"\nModèle entraîné et sauvegardé!")
    print(f"Coefficients: {model.coef_[0]}")
    print(f"Intercept: {model.intercept_[0]}")
    
    # Sauvegarder aussi le seuil pour référence
    metadata = {
        'model_type': 'logistic_regression',
        'features': ['size', 'nb_rooms', 'garden'],
        'price_threshold': price_median,
        'classes': ['pas_cher', 'cher']
    }
    joblib.dump(metadata, "logistic_regression_metadata.joblib")
    
    return model, price_median

if __name__ == "__main__":
    build_logistic_model()