#!/usr/bin/env python3
"""
Script d'entraînement d'un arbre de décision sur le dataset houses.
"""

import pandas as pd 
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import joblib
import numpy as np

def build_decision_tree_classifier():
    """Entraîne un arbre de décision pour classification."""
    print("=== Entraînement d'un arbre de décision (classification) ===")
    
    # Charger les données
    df = pd.read_csv('houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    
    # Convertir en problème de classification binaire
    price_median = y.median()
    print(f"Prix médian: {price_median:.2f}")
    
    # Créer la variable cible binaire: 1 = cher, 0 = pas cher
    y_binary = (y > price_median).astype(int)
    
    print(f"Distribution des classes:")
    print(f"  Pas cher (0): {sum(y_binary == 0)} maisons")
    print(f"  Cher (1): {sum(y_binary == 1)} maisons")
    
    # Entraîner l'arbre de décision (classification)
    model = DecisionTreeClassifier(
        max_depth=5,  # Limiter la profondeur pour éviter l'overfitting
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(X, y_binary)
    
    # Sauvegarder le modèle
    joblib.dump(model, "decision_tree_classifier.joblib")
    
    print(f"\nArbre de décision (classification) entraîné et sauvegardé!")
    print(f"Profondeur de l'arbre: {model.tree_.max_depth}")
    print(f"Nombre de feuilles: {model.tree_.n_leaves}")
    print(f"Nombre de noeuds: {model.tree_.node_count}")
    
    # Test rapide
    test_sample = X.iloc[0:1]
    prediction_proba = model.predict_proba(test_sample)
    prediction_class = model.predict(test_sample)
    
    print(f"\nTest sur le premier échantillon:")
    print(f"Features: {test_sample.values[0]}")
    print(f"Probabilité classe 0: {prediction_proba[0][0]:.4f}")
    print(f"Probabilité classe 1: {prediction_proba[0][1]:.4f}")
    print(f"Classe prédite: {prediction_class[0]}")
    print(f"Classe réelle: {y_binary.iloc[0]}")
    
    # Sauvegarder les métadonnées
    metadata = {
        'model_type': 'decision_tree_classifier',
        'features': ['size', 'nb_rooms', 'garden'],
        'price_threshold': price_median,
        'classes': ['pas_cher', 'cher'],
        'max_depth': model.tree_.max_depth,
        'n_leaves': model.tree_.n_leaves,
        'n_nodes': model.tree_.node_count
    }
    joblib.dump(metadata, "decision_tree_classifier_metadata.joblib")
    
    return model, price_median

def build_decision_tree_regressor():
    """Entraîne un arbre de décision pour régression."""
    print("\n=== Entraînement d'un arbre de décision (régression) ===")
    
    # Charger les données
    df = pd.read_csv('houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    y = df['price']
    
    print(f"Dataset: {len(X)} échantillons")
    print(f"Prix moyen: {y.mean():.2f}")
    print(f"Prix min/max: {y.min():.2f} / {y.max():.2f}")
    
    # Entraîner l'arbre de décision (régression)
    model = DecisionTreeRegressor(
        max_depth=6,  # Profondeur légèrement plus importante pour la régression
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(X, y)
    
    # Sauvegarder le modèle
    joblib.dump(model, "decision_tree_regressor.joblib")
    
    print(f"\nArbre de décision (régression) entraîné et sauvegardé!")
    print(f"Profondeur de l'arbre: {model.tree_.max_depth}")
    print(f"Nombre de feuilles: {model.tree_.n_leaves}")
    print(f"Nombre de noeuds: {model.tree_.node_count}")
    
    # Test rapide
    test_sample = X.iloc[0:1]
    prediction = model.predict(test_sample)
    
    print(f"\nTest sur le premier échantillon:")
    print(f"Features: {test_sample.values[0]}")
    print(f"Prédiction: {prediction[0]:.2f}")
    print(f"Valeur réelle: {y.iloc[0]:.2f}")
    print(f"Erreur: {abs(prediction[0] - y.iloc[0]):.2f}")
    
    # Sauvegarder les métadonnées
    metadata = {
        'model_type': 'decision_tree_regressor',
        'features': ['size', 'nb_rooms', 'garden'],
        'max_depth': model.tree_.max_depth,
        'n_leaves': model.tree_.n_leaves,
        'n_nodes': model.tree_.node_count
    }
    joblib.dump(metadata, "decision_tree_regressor_metadata.joblib")
    
    return model

if __name__ == "__main__":
    # Entraîner les deux types d'arbres
    classifier_model, threshold = build_decision_tree_classifier()
    regressor_model = build_decision_tree_regressor()
    
    print(f"\n{'='*60}")
    print("Arbres de décision entraînés avec succès!")
    print("Fichiers créés:")
    print("- decision_tree_classifier.joblib")
    print("- decision_tree_regressor.joblib")
    print("- Métadonnées correspondantes")