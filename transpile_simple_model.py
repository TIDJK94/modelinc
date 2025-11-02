
import joblib
import numpy as np
import pandas as pd
import os
import subprocess
from pathlib import Path
import math

def detect_model_type(model):
    """Détecte le type de modèle (linéaire, logistique, ou arbre de décision)."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    
    if isinstance(model, LinearRegression):
        return 'linear'
    elif isinstance(model, LogisticRegression):
        return 'logistic'
    elif isinstance(model, DecisionTreeClassifier):
        return 'tree_classifier'
    elif isinstance(model, DecisionTreeRegressor):
        return 'tree_regressor'
    else:
        raise ValueError(f"Type de modèle non supporté: {type(model).__name__}")

def load_model(model_path):
    """Charge le modèle depuis un fichier joblib."""
    print(f"Chargement du modèle depuis {model_path}")
    model = joblib.load(model_path)
    model_type = detect_model_type(model)
    print(f"Modèle chargé : {type(model).__name__} (type: {model_type})")
    return model, model_type

def extract_coefficients(model, model_type):
    """Extrait les paramètres du modèle selon son type."""
    if model_type == 'logistic':
        # Pour la régression logistique, coef_ est 2D (n_classes, n_features)
        coefficients = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
        intercept = model.intercept_[0] if hasattr(model.intercept_, '__len__') else model.intercept_
        print(f"Coefficients: {coefficients}")
        print(f"Intercept: {intercept}")
        return coefficients, intercept
    elif model_type == 'linear':
        # Pour la régression linéaire
        coefficients = model.coef_
        intercept = model.intercept_
        print(f"Coefficients: {coefficients}")
        print(f"Intercept: {intercept}")
        return coefficients, intercept
    elif model_type in ['tree_classifier', 'tree_regressor']:
        # Pour les arbres de décision, on extrait la structure de l'arbre
        tree = model.tree_
        print(f"Structure de l'arbre:")
        print(f"  Profondeur: {tree.max_depth}")
        print(f"  Nombre de noeuds: {tree.node_count}")
        print(f"  Nombre de feuilles: {tree.n_leaves}")
        return tree, None
    else:
        raise ValueError(f"Type de modèle non supporté: {model_type}")


def generate_c_prediction_function(coefficients_or_tree, intercept, n_features, model_type):
    """Génère la fonction C de prédiction selon le type de modèle."""
    
    if model_type == 'linear':
        return generate_c_linear_prediction(coefficients_or_tree, intercept, n_features)
    elif model_type == 'logistic':
        return generate_c_logistic_prediction(coefficients_or_tree, intercept, n_features)
    elif model_type == 'tree_classifier':
        return generate_c_tree_classifier_prediction(coefficients_or_tree, n_features)
    elif model_type == 'tree_regressor':
        return generate_c_tree_regressor_prediction(coefficients_or_tree, n_features)
    else:
        raise ValueError(f"Type de modèle non supporté: {model_type}")

def generate_c_linear_prediction(coefficients, intercept, n_features):
    """Génère la fonction C pour régression linéaire."""
    
    c_code = f"""#include <stdio.h>
#include <stdlib.h>

// Fonction de prédiction pour régression linéaire
float prediction(float *features, int n_features) {{
    // Vérification du nombre de features
    if (n_features != {n_features}) {{
        printf("Erreur: le modèle attend %d features, reçu %d\\n", {n_features}, n_features);
        return 0.0f;
    }}
    
    // Calcul de la prédiction : y = intercept + sum(coef_i * feature_i)
    float result = {intercept:.10f}f; // intercept
    
"""
    
    for i, coef in enumerate(coefficients):
        c_code += f"    result += {coef:.10f}f * features[{i}];  // coef[{i}] * feature[{i}]\n"
    
    c_code += """
    return result;
}

"""
    return c_code

def generate_c_logistic_prediction(coefficients, intercept, n_features):
    """Génère la fonction C pour régression logistique."""
    
    c_code = f"""#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Fonction sigmoid pour la régression logistique
float sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

// Fonction de prédiction pour régression logistique
// Retourne la probabilité de la classe 1
float prediction_proba(float *features, int n_features) {{
    // Vérification du nombre de features
    if (n_features != {n_features}) {{
        printf("Erreur: le modèle attend %d features, reçu %d\\n", {n_features}, n_features);
        return 0.0f;
    }}
    
    // Calcul du score logit : z = intercept + sum(coef_i * feature_i)
    float logit = {intercept:.10f}f; // intercept
    
"""
    
    for i, coef in enumerate(coefficients):
        c_code += f"    logit += {coef:.10f}f * features[{i}];  // coef[{i}] * feature[{i}]\n"
    
    c_code += """
    // Application de la fonction sigmoid
    return sigmoid(logit);
}

// Fonction de prédiction de classe (0 ou 1)
int prediction(float *features, int n_features) {
    float proba = prediction_proba(features, n_features);
    return (proba >= 0.5f) ? 1 : 0;
}

"""
    return c_code

def generate_c_tree_classifier_prediction(tree, n_features):
    """Génère la fonction C pour arbre de décision (classification)."""
    
    c_code = f"""#include <stdio.h>
#include <stdlib.h>

// Structure pour représenter un noeud de l'arbre
typedef struct {{
    int feature;           // Index de la feature (-1 pour les feuilles)
    float threshold;       // Seuil de décision
    float value;          // Valeur de prédiction (pour les feuilles)
    int left_child;       // Index du fils gauche (-1 si pas de fils)
    int right_child;      // Index du fils droit (-1 si pas de fils)
    int is_leaf;          // 1 si c'est une feuille, 0 sinon
}} TreeNode;

// Définition de l'arbre (généré automatiquement)
TreeNode tree_nodes[] = {{
"""
    
    # Générer les noeuds de l'arbre
    for i in range(tree.node_count):
        feature = tree.feature[i]
        threshold = tree.threshold[i]
        left_child = tree.children_left[i] if tree.children_left[i] != -1 else -1
        right_child = tree.children_right[i] if tree.children_right[i] != -1 else -1
        is_leaf = 1 if left_child == -1 and right_child == -1 else 0
        
        # Pour les feuilles, prendre la classe majoritaire
        if is_leaf:
            # tree.value[i] contient [n_samples_class_0, n_samples_class_1]
            class_counts = tree.value[i][0]
            predicted_class = 1 if class_counts[1] > class_counts[0] else 0
            value = float(predicted_class)
        else:
            value = 0.0
            
        c_code += f"    {{{feature}, {threshold:.6f}f, {value}f, {left_child}, {right_child}, {is_leaf}}},\n"
    
    c_code += f"""
}};

// Fonction de prédiction récursive
int predict_node(float *features, int node_idx) {{
    TreeNode node = tree_nodes[node_idx];
    
    if (node.is_leaf) {{
        return (int)node.value;
    }}
    
    if (features[node.feature] <= node.threshold) {{
        return predict_node(features, node.left_child);
    }} else {{
        return predict_node(features, node.right_child);
    }}
}}

// Fonction de prédiction principale pour arbre de décision (classification)
int prediction(float *features, int n_features) {{
    // Vérification du nombre de features
    if (n_features != {n_features}) {{
        printf("Erreur: le modèle attend %d features, reçu %d\\n", {n_features}, n_features);
        return -1;
    }}
    
    return predict_node(features, 0);  // Commencer par le noeud racine (index 0)
}}

// Fonction pour obtenir la probabilité (approximative)
float prediction_proba(float *features, int n_features) {{
    int predicted_class = prediction(features, n_features);
    return (predicted_class == 1) ? 0.8f : 0.2f;  // Approximation simple
}}

"""
    return c_code

def generate_c_tree_regressor_prediction(tree, n_features):
    """Génère la fonction C pour arbre de décision (régression)."""
    
    c_code = f"""#include <stdio.h>
#include <stdlib.h>

// Structure pour représenter un noeud de l'arbre
typedef struct {{
    int feature;           // Index de la feature (-1 pour les feuilles)
    float threshold;       // Seuil de décision
    float value;          // Valeur de prédiction (pour les feuilles)
    int left_child;       // Index du fils gauche (-1 si pas de fils)
    int right_child;      // Index du fils droit (-1 si pas de fils)
    int is_leaf;          // 1 si c'est une feuille, 0 sinon
}} TreeNode;

// Définition de l'arbre (généré automatiquement)
TreeNode tree_nodes[] = {{
"""
    
    # Générer les noeuds de l'arbre
    for i in range(tree.node_count):
        feature = tree.feature[i]
        threshold = tree.threshold[i]
        left_child = tree.children_left[i] if tree.children_left[i] != -1 else -1
        right_child = tree.children_right[i] if tree.children_right[i] != -1 else -1
        is_leaf = 1 if left_child == -1 and right_child == -1 else 0
        
        # Pour les feuilles, prendre la valeur moyenne
        if is_leaf:
            value = tree.value[i][0][0]  # Valeur de régression
        else:
            value = 0.0
            
        c_code += f"    {{{feature}, {threshold:.6f}f, {value:.6f}f, {left_child}, {right_child}, {is_leaf}}},\n"
    
    c_code += f"""
}};

// Fonction de prédiction récursive
float predict_node(float *features, int node_idx) {{
    TreeNode node = tree_nodes[node_idx];
    
    if (node.is_leaf) {{
        return node.value;
    }}
    
    if (features[node.feature] <= node.threshold) {{
        return predict_node(features, node.left_child);
    }} else {{
        return predict_node(features, node.right_child);
    }}
}}

// Fonction de prédiction principale pour arbre de décision (régression)
float prediction(float *features, int n_features) {{
    // Vérification du nombre de features
    if (n_features != {n_features}) {{
        printf("Erreur: le modèle attend %d features, reçu %d\\n", {n_features}, n_features);
        return 0.0f;
    }}
    
    return predict_node(features, 0);  // Commencer par le noeud racine (index 0)
}}

"""
    return c_code


def generate_c_main_function(test_data, model_type):
    """Génère la fonction main avec des données de test selon le type de modèle."""
    
    if model_type == 'linear':
        return generate_c_main_linear(test_data)
    elif model_type == 'logistic':
        return generate_c_main_logistic(test_data)
    elif model_type == 'tree_classifier':
        return generate_c_main_tree_classifier(test_data)
    elif model_type == 'tree_regressor':
        return generate_c_main_tree_regressor(test_data)
    else:
        raise ValueError(f"Type de modèle non supporté: {model_type}")

def generate_c_main_linear(test_data):
    """Génère la fonction main pour régression linéaire."""
    
    c_code = """// Fonction principale pour tester la prédiction linéaire
int main() {
    printf("=== Test du modèle de régression linéaire transpilé ===\\n");
    
"""
    
    # Générer plusieurs cas de test
    for i, (features, expected) in enumerate(test_data):
        # Créer le tableau statique des features
        features_str = ", ".join([f"{f:.6f}f" for f in features])
        
        c_code += f"""    
    // Test {i+1}
    float test_features_{i+1}[] = {{{features_str}}};
    float predicted_{i+1} = prediction(test_features_{i+1}, {len(features)});
    
    printf("Test {i+1}:\\n");
    printf("  Features: [");"""
        
        for j in range(len(features)):
            c_code += f"""
    printf("%.3f", test_features_{i+1}[{j}]);"""
            if j < len(features) - 1:
                c_code += """
    printf(", ");"""
        
        c_code += f"""
    printf("]\\n");
    printf("  Prédiction C: %.2f\\n", predicted_{i+1});
    printf("  Attendu: {expected:.2f}\\n");
    printf("  Différence: %.2f\\n\\n", predicted_{i+1} - {expected:.2f}f);
"""
    
    c_code += """    
    return 0;
}
"""
    
    return c_code

def generate_c_main_logistic(test_data):
    """Génère la fonction main pour régression logistique."""
    
    c_code = """// Fonction principale pour tester la prédiction logistique
int main() {
    printf("=== Test du modèle de régression logistique transpilé ===\\n");
    
"""
    
    # Pour la logistique, test_data contient (features, proba_classe_1, classe_predite)
    for i, (features, expected_proba, expected_class) in enumerate(test_data):
        # Créer le tableau statique des features
        features_str = ", ".join([f"{f:.6f}f" for f in features])
        
        c_code += f"""    
    // Test {i+1}
    float test_features_{i+1}[] = {{{features_str}}};
    float predicted_proba_{i+1} = prediction_proba(test_features_{i+1}, {len(features)});
    int predicted_class_{i+1} = prediction(test_features_{i+1}, {len(features)});
    
    printf("Test {i+1}:\\n");
    printf("  Features: [");"""
        
        for j in range(len(features)):
            c_code += f"""
    printf("%.3f", test_features_{i+1}[{j}]);"""
            if j < len(features) - 1:
                c_code += """
    printf(", ");"""
        
        c_code += f"""
    printf("]\\n");
    printf("  Probabilité classe 1: %.4f\\n", predicted_proba_{i+1});
    printf("  Classe prédite: %d\\n", predicted_class_{i+1});
    printf("  Probabilité attendue: {expected_proba:.4f}\\n");
    printf("  Classe attendue: {expected_class}\\n");
    printf("  Différence proba: %.4f\\n\\n", predicted_proba_{i+1} - {expected_proba:.4f}f);
"""
    
    c_code += """    
    return 0;
}
"""
    
    return c_code

def generate_c_main_tree_classifier(test_data):
    """Génère la fonction main pour arbre de décision (classification)."""
    
    c_code = """// Fonction principale pour tester l'arbre de décision (classification)
int main() {
    printf("=== Test de l'arbre de décision (classification) transpilé ===\\n");
    
"""
    
    # Pour les arbres, test_data contient (features, expected_proba, expected_class)
    for i, (features, expected_proba, expected_class) in enumerate(test_data):
        # Créer le tableau statique des features
        features_str = ", ".join([f"{f:.6f}f" for f in features])
        
        c_code += f"""    
    // Test {i+1}
    float test_features_{i+1}[] = {{{features_str}}};
    float predicted_proba_{i+1} = prediction_proba(test_features_{i+1}, {len(features)});
    int predicted_class_{i+1} = prediction(test_features_{i+1}, {len(features)});
    
    printf("Test {i+1}:\\n");
    printf("  Features: [");"""
        
        for j in range(len(features)):
            c_code += f"""
    printf("%.3f", test_features_{i+1}[{j}]);"""
            if j < len(features) - 1:
                c_code += """
    printf(", ");"""
        
        c_code += f"""
    printf("]\\n");
    printf("  Classe prédite: %d\\n", predicted_class_{i+1});
    printf("  Probabilité approx: %.4f\\n", predicted_proba_{i+1});
    printf("  Classe attendue: {expected_class}\\n");
    printf("  Probabilité attendue: {expected_proba:.4f}\\n\\n");
"""
    
    c_code += """    
    return 0;
}
"""
    
    return c_code

def generate_c_main_tree_regressor(test_data):
    """Génère la fonction main pour arbre de décision (régression)."""
    
    c_code = """// Fonction principale pour tester l'arbre de décision (régression)
int main() {
    printf("=== Test de l'arbre de décision (régression) transpilé ===\\n");
    
"""
    
    # Pour la régression, test_data contient (features, expected_value)
    for i, (features, expected) in enumerate(test_data):
        # Créer le tableau statique des features
        features_str = ", ".join([f"{f:.6f}f" for f in features])
        
        c_code += f"""    
    // Test {i+1}
    float test_features_{i+1}[] = {{{features_str}}};
    float predicted_{i+1} = prediction(test_features_{i+1}, {len(features)});
    
    printf("Test {i+1}:\\n");
    printf("  Features: [");"""
        
        for j in range(len(features)):
            c_code += f"""
    printf("%.3f", test_features_{i+1}[{j}]);"""
            if j < len(features) - 1:
                c_code += """
    printf(", ");"""
        
        c_code += f"""
    printf("]\\n");
    printf("  Prédiction C: %.2f\\n", predicted_{i+1});
    printf("  Attendu: {expected:.2f}\\n");
    printf("  Différence: %.2f\\n\\n", predicted_{i+1} - {expected:.2f}f);
"""
    
    c_code += """    
    return 0;
}
"""
    
    return c_code


def create_test_data(model_path, model_type, n_samples=3):
    """Utilitaire pour créer des données de test selon le type de modèle."""
    
    # Charger le dataset original
    df = pd.read_csv('houses.csv')
    X = df[['size', 'nb_rooms', 'garden']]
    
    # Charger le modèle pour générer les prédictions attendues
    model = joblib.load(model_path)
    
    # Sélectionner quelques échantillons
    test_indices = [0, 10, 20]  # Indices des échantillons à utiliser
    test_data = []
    
    for idx in test_indices:
        if idx < len(X):
            features = X.iloc[idx].values
            
            if model_type == 'linear':
                # Pour la régression linéaire
                expected = model.predict([features])[0]
                test_data.append((features, expected))
            
            elif model_type == 'logistic':
                # Pour la régression logistique
                expected_proba = model.predict_proba([features])[0][1]  # Probabilité classe 1
                expected_class = model.predict([features])[0]
                test_data.append((features, expected_proba, expected_class))
            
            elif model_type == 'tree_classifier':
                # Pour l'arbre de décision (classification)
                expected_proba = model.predict_proba([features])[0][1]  # Probabilité classe 1
                expected_class = model.predict([features])[0]
                test_data.append((features, expected_proba, expected_class))
            
            elif model_type == 'tree_regressor':
                # Pour l'arbre de décision (régression)
                expected = model.predict([features])[0]
                test_data.append((features, expected))
    
    return test_data


def save_c_code(c_code, output_path):
    """Sauvegarde le code C dans un fichier."""
    print(f"Sauvegarde du code C dans {output_path}")
    with open(output_path, 'w') as f:
        f.write(c_code)
    print(f"Code C sauvegardé avec succès !")


def compile_c_code(c_file_path, compile_directly=True):
    """Affiche et optionnellement exécute la commande de compilation."""
    executable_path = c_file_path.replace('.c', '')
    compile_command = f"gcc -o {executable_path} {c_file_path} -lm"
    
    print(f"{compile_command}")
    
    if compile_directly:
        try:
            result = subprocess.run(compile_command.split(), 
                                  capture_output=True, text=True, cwd=Path(c_file_path).parent)
            
            if result.returncode == 0:
                
                # Exécuter le programme compilé
                print(f"\n=== Exécution de {executable_path} ===")
                exec_result = subprocess.run([f"./{Path(executable_path).name}"], 
                                           capture_output=True, text=True, cwd=Path(c_file_path).parent)
                
                if exec_result.returncode == 0:
                    print(exec_result.stdout)
                else:
                    print(f"Erreur d'exécution: {exec_result.stderr}")
                    
            else:
                print(f"Erreur de compilation: {result.stderr}")
                
        except Exception as e:
            print(f"Erreur lors de la compilation: {e}")

    return compile_command


def main():
    """Fonction principale avec détection automatique du type de modèle."""
    
    # Configuration par défaut - peut être modifiée
    model_paths = {
        'linear': "regression.joblib",
        'logistic': "logistic_regression.joblib",
        'tree_classifier': "decision_tree_classifier.joblib",
        'tree_regressor': "decision_tree_regressor.joblib"
    }
    
    print("=== Transpilateur de modèles scikit-learn vers C ===")
    print("Modèles supportés: régression linéaire, logistique et arbres de décision\n")
    
    # Détecter quel modèle est disponible
    available_models = []
    for model_type, path in model_paths.items():
        if os.path.exists(path):
            available_models.append((model_type, path))
    
    if not available_models:
        print("Aucun modèle trouvé!")
        print("Fichiers recherchés:")
        for model_type, path in model_paths.items():
            print(f"  - {path} (pour {model_type})")
        return
    
    # Traiter chaque modèle disponible
    for model_type, model_path in available_models:
        print(f"\n{'='*60}")
        print(f"Traitement du modèle: {model_path} (type: {model_type})")
        print(f"{'='*60}")
        
        try:
            # Charger le modèle
            model, detected_type = load_model(model_path)
            assert detected_type == model_type, f"Type détecté ({detected_type}) != attendu ({model_type})"
            
            # Extraire les paramètres du modèle
            coefficients_or_tree, intercept = extract_coefficients(model, model_type)
            
            # Calculer n_features selon le type de modèle
            if model_type in ['tree_classifier', 'tree_regressor']:
                n_features = coefficients_or_tree.n_features_in_ if hasattr(coefficients_or_tree, 'n_features_in_') else 3
            else:
                n_features = len(coefficients_or_tree)
            
            # Créer les données de test
            test_data = create_test_data(model_path, model_type)
            print(f"Données de test créées: {len(test_data)} échantillons")
            
            # Générer le code C
            print(f"\nGénération du code C pour {model_type}...")
            c_prediction = generate_c_prediction_function(coefficients_or_tree, intercept, n_features, model_type)
            c_main = generate_c_main_function(test_data, model_type)
            
            # Combiner le code
            full_c_code = c_prediction + c_main
            
            # Nom de fichier de sortie
            if model_type in ['tree_classifier', 'tree_regressor']:
                output_c_file = f"{model_type}_model.c"
            else:
                output_c_file = f"{model_type}_regression_model.c"
            
            # Sauvegarder
            save_c_code(full_c_code, output_c_file)
            
            # Compiler
            compile_c_code(output_c_file, compile_directly=True)
            
            print(f"Modèle {model_type} transpilé avec succès!")
            print(f"Fichier C: {output_c_file}")
            print(f"Features: {n_features}")
            
            if model_type in ['tree_classifier', 'tree_regressor']:
                print(f"Arbre: {coefficients_or_tree.node_count} noeuds, {coefficients_or_tree.n_leaves} feuilles")
            else:
                print(f"Coefficients: {coefficients_or_tree}")
                print(f"Intercept: {intercept}")
            
        except Exception as e:
            print(f"Erreur avec le modèle {model_path}: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("Transpilation terminée!")

if __name__ == "__main__":
    main()