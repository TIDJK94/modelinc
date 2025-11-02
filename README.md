# Transpilateur de Modèles ML vers C

Ce projet convertit des modèles scikit-learn (régression linéaire, logistique et arbres de décision) en code C exécutable.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### 1. Entraîner les modèles

```bash
python train_model.py           # Crée regression.joblib
python train_logistic_model.py  # Crée logistic_regression.joblib
python train_decision_tree.py   # Crée decision_tree_*.joblib
```

### 2. Générer le code C

```bash
python transpile_simple_model.py
```

Cette commande génère automatiquement :
- `linear_regression_model.c` et son exécutable
- `logistic_regression_model.c` et son exécutable  
- `tree_classifier_model.c` et son exécutable
- `tree_regressor_model.c` et son exécutable

### 3. Tester les modèles C

```bash
./linear_regression_model      # Prédictions de prix
./logistic_regression_model    # Classification binaire
./tree_classifier_model        # Classification par arbre
./tree_regressor_model         # Régression par arbre
```

## Structure des fichiers

```
houses.csv                    # Dataset immobilier (size, nb_rooms, garden, price)
train_model.py               # Entraînement régression linéaire
train_logistic_model.py      # Entraînement régression logistique
train_decision_tree.py       # Entraînement arbres de décision
transpile_simple_model.py    # Transpilateur principal
*.c                         # Code C généré
```

## Fonctionnement

Le transpilateur :
1. Charge les modèles sauvés (.joblib)
2. Extrait les paramètres (coefficients ou structure d'arbre)
3. Génère du code C optimisé
4. Compile automatiquement avec gcc

### Régression linéaire
Génère une fonction `prediction()` qui calcule : `y = intercept + sum(coef_i * x_i)`

### Régression logistique  
Génère :
- `prediction_proba()` : probabilité avec fonction sigmoid
- `prediction()` : classe binaire (0/1)

### Arbres de décision
Génère :
- Structure `TreeNode` avec les noeuds et seuils
- `prediction()` récursive selon les conditions
- Support classification et régression

## Utilisation du code C

```c
float features[] = {150.0f, 3.0f, 1.0f};

// Régression linéaire
float prix = prediction(features, 3);

// Régression logistique
float proba = prediction_proba(features, 3);  // Probabilité "cher"
int classe = prediction(features, 3);         // 0=pas cher, 1=cher

// Arbres de décision
int classe_arbre = prediction(features, 3);   // Classification
float prix_arbre = prediction(features, 3);   // Régression
```

## Utilisation complète
```
# Entraîner tous les modèles
python train_model.py
python train_logistic_model.py  
python train_decision_tree.py

# Transpiler automatiquement tous les types
python transpile_simple_model.py

# Tester tous les exécutables
./linear_regression_model     # Prix continus
./logistic_regression_model   # Classes binaires (probabiliste)
./tree_classifier_model       # Classes binaires (règles)
./tree_regressor_model        # Prix continus (règles)
```