import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def prepare_data(filepath):
    """
    Charge et prépare les données à partir du fichier CSV.
    Effectue les étapes de nettoyage en remplaçant les 0 anormaux par la médiane.
    """
    print("=== Étape 1 : Préparation des données ===")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Le fichier {filepath} est introuvable.")
        
    # Charger le fichier diabetes.csv
    df = pd.read_csv(filepath)
    
    # Afficher les dimensions du dataset
    print(f"Dimensions du dataset : {df.shape[0]} lignes, {df.shape[1]} colonnes\n")
    
    # Afficher les premières lignes
    print("Aperçu des 5 premières lignes :")
    print(df.head(), "\n")
    
    # Vérifier les valeurs manquantes
    print("Valeurs manquantes initiales par colonne :")
    print(df.isnull().sum(), "\n")
    
    # Vérifier les doublons
    duplicates = df.duplicated().sum()
    print(f"Nombre de doublons détectés : {duplicates}\n")
    
    # Afficher des statistiques descriptives
    print("Statistiques descriptives initiales :")
    print(df.describe(), "\n")
    
    # Remplacer les valeurs 0 anormales par NaN dans les colonnes spécifiées
    columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    print(f"Remplacement des 0 par NaN dans les colonnes : {columns_with_zeros}")
    for col in columns_with_zeros:
        df[col] = df[col].replace(0, np.nan)
        
    print("Valeurs manquantes après remplacement des 0 par NaN :")
    print(df.isnull().sum(), "\n")
    
    # Calculer et stocker les médianes pour chaque colonne de prétraitement
    medians = {}
    print("Remplacement des NaN par la médiane de chaque colonne...")
    for col in columns_with_zeros:
        median_value = df[col].median()
        medians[col] = median_value
        df[col] = df[col].fillna(median_value)
        print(f"  - Médiane pour '{col}' : {median_value}")
    print()
    
    # Séparer les variables explicatives X et la variable cible y
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']
    
    # Faire un train_test_split avec test_size=0.2 et random_state=42
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, medians

def evaluate_model(model, X_test, y_test, model_name):
    """
    Évalue un modèle et affiche ses métriques de performance.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred)
    
    print(f"=== Évaluation du modèle : {model_name} ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("\nMatrice de confusion :")
    print(cm)
    print("\nRapport de classification :")
    print(cr)
    print("-" * 50)
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': cr
    }

def train_and_save():
    """
    Entraîne les deux modèles, compare leurs performances et sauvegarde les artéfacts.
    """
    # Dossier de sauvegarde des modèles
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Préparer les données
    X_train, X_test, y_train, y_test, medians = prepare_data('diabetes.csv')
    
    # 1. Decision Tree Classifier
    dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_metrics = evaluate_model(dt_model, X_test, y_test, "Decision Tree (max_depth=4)")
    
    # 2. Random Forest Classifier
    rf_model = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=1)
    rf_model.fit(X_train, y_train)
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest (n_estimators=80, max_depth=6)")
    
    # Sauvegarder les modèles
    dt_path = os.path.join(models_dir, 'decision_tree_model.pkl')
    rf_path = os.path.join(models_dir, 'random_forest_model.pkl')
    medians_path = os.path.join(models_dir, 'medians.pkl')
    
    joblib.dump(dt_model, dt_path)
    joblib.dump(rf_model, rf_path)
    joblib.dump(medians, medians_path)
    
    print("=== Sauvegarde ===")
    print(f"Modèle Decision Tree sauvegardé sous : {dt_path}")
    print(f"Modèle Random Forest sauvegardé sous : {rf_path}")
    print(f"Médianes de prétraitement sauvegardées sous : {medians_path}\n")
    
    # Comparer et choisir le meilleur modèle selon le F1-score
    print("=== Sélection du Meilleur Modèle ===")
    if rf_metrics['f1_score'] >= dt_metrics['f1_score']:
        best_model = rf_model
        best_name = "Random Forest"
        best_f1 = rf_metrics['f1_score']
    else:
        best_model = dt_model
        best_name = "Decision Tree"
        best_f1 = dt_metrics['f1_score']
        
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(best_model, best_model_path)
    
    print(f"Le meilleur modèle selon le F1-score est : {best_name} (F1-score = {best_f1:.4f})")
    print(f"Sauvegardé en tant que modèle de référence sous : {best_model_path}\n")

if __name__ == "__main__":
    train_and_save()
