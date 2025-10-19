# scripts/train_random_forest.py
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

DATA_FILE = "../data/processed_dataset.csv"
MODEL_DIR = "../models/random_forest"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_model():
    print("--- Training Random Forest Model ---")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Run preprocess_data.py first.")
    
    df = pd.read_csv(DATA_FILE)
    df.dropna(subset=['text', 'assignee'], inplace=True)

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words='english')
    X = vectorizer.fit_transform(df['text'])
    
    le = LabelEncoder()
    y = le.fit_transform(df['assignee'])

    print("Training model on the full dataset...")
    model = RandomForestClassifier(n_estimators=150, random_state=42, class_weight='balanced', n_jobs=-1, max_depth=50)
    model.fit(X, y)

    print("Saving model and helper files...")
    joblib.dump(model, os.path.join(MODEL_DIR, "model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))
    
    print(f"✅ Model artifacts saved to: {MODEL_DIR}")

if __name__ == "__main__":
    train_model()