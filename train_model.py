# train_simple_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

def train_and_save_simple_model():
    """
    Trains a model using only the most important features and saves the artifacts.
    """
    print("Simplified model training process started...")

    # Define the most impactful features to be used
    # These are often identified through feature importance analysis
    important_features = [
        'age',
        'thalach', # max heart rate
        'oldpeak', # ST depression
        'cp',      # chest pain type
        'ca',      # number of major vessels
        'thal',    # thalassemia
        'target'   # The target variable must be included for training
    ]
    
    numerical_features = ['age', 'thalach', 'oldpeak']
    categorical_features = ['cp', 'ca', 'thal']

    # 1. Load Data and select only important features
    try:
        df = pd.read_csv('heart-disease.csv')
        df_simple = df[important_features]
    except FileNotFoundError:
        print("Error: 'heart-disease.csv' not found.")
        return
    except KeyError:
        print("Error: One of the specified important features is not in the CSV.")
        return

    # 2. Preprocessing & One-Hot Encoding
    df_processed = pd.get_dummies(df_simple, columns=categorical_features, drop_first=True)

    # 3. Define Features (X) and Target (y)
    X = df_processed.drop('target', axis=1)
    y = df_processed['target']

    # 4. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Scale Numerical Features
    scaler = StandardScaler()
    X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test[numerical_features] = scaler.transform(X_test[numerical_features])

    # 6. Train the Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print(f"Simplified model trained with an accuracy of: {model.score(X_test, y_test):.2f}")

    # 7. Save the new simplified Model and Scaler
    with open('simple_model.pkl', 'wb') as model_file:
        pickle.dump(model, model_file)
    with open('simple_scaler.pkl', 'wb') as scaler_file:
        pickle.dump(scaler, scaler_file)

    print("Simplified model and scaler saved successfully.")

if __name__ == "__main__":
    train_and_save_simple_model()