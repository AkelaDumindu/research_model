# scripts/evaluate_model.py
import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

def apk(actual, predicted, k=5):
    if predicted[0] == actual:
        return 1.0
    for i, p in enumerate(predicted[:k]):
        if p == actual:
            return 1.0 / (i + 1.0)
    return 0.0

def mapk(actual, predicted, k=5):
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])

def mrr_score(actual, predicted):
    return mapk(actual, predicted, k=len(predicted[0]))

def evaluate(model_dir):
    print(f"\n--- Evaluating Model: {os.path.basename(model_dir)} ---")
    DATA_FILE = "../data/processed_dataset.csv"
    
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    vec = joblib.load(os.path.join(model_dir, "vectorizer.joblib"))
    le = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    
    df = pd.read_csv(DATA_FILE)
    df.dropna(subset=['text', 'assignee'], inplace=True)
    
    X = vec.transform(df['text'])
    y = le.transform(df['assignee'])

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    y_true_str = le.inverse_transform(y_test)

    print("Predicting probabilities on the test set...")
    probs = model.predict_proba(X_test)
    
    top_k_indices = np.argsort(probs, axis=1)[:, ::-1][:, :5]
    top_k_labels = [le.classes_[indices] for indices in top_k_indices]
    
    map_at_5 = mapk(y_true_str, top_k_labels, k=5)
    mrr = mrr_score(y_true_str, top_k_labels)
    top1_accuracy = np.mean([1 if a == p[0] else 0 for a, p in zip(y_true_str, top_k_labels)])
    
    print(f"MAP@5: {map_at_5:.4f}")
    print(f"MRR: {mrr:.4f}")
    print(f"Top-1 Accuracy: {top1_accuracy:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_model.py <model_name>\nExample: python evaluate_model.py logistic_regression")
        sys.exit(1)
        
    model_name = sys.argv[1]
    model_path = os.path.join("../models", model_name)
    if not os.path.isdir(model_path):
        print(f"Error: Model directory not found at {model_path}")
        sys.exit(1)
        
    evaluate(model_path)