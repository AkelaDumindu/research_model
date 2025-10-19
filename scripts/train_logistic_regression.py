# scripts/train_logistic_regression.py
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

DATA_FILE = "../data/processed_dataset.csv"
MODEL_DIR = "../models/logistic_regression"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_model():
    print("--- Training Logistic Regression Model ---")
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Run preprocess_data.py first.")
    
    df = pd.read_csv(DATA_FILE)
    df.dropna(subset=['text', 'assignee'], inplace=True)

    # FIX 1: Ensure the 'text' column is explicitly treated as a string.
    # This prevents errors if some rows were accidentally saved as numbers or other types.
    df['text'] = df['text'].astype(str)

    # FIX 2: Check if the dataframe is empty after cleaning.
    # This provides a clean error message instead of crashing during vectorization.
    if df.empty:
        raise ValueError("The processed dataset is empty. Please check the output of preprocess_data.py.")

    print(f"Training on {len(df)} rows.")

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words='english')
    X = vectorizer.fit_transform(df['text'])
    
    le = LabelEncoder()
    y = le.fit_transform(df['assignee'])

    print("Training model on the full dataset...")
    model = LogisticRegression(max_iter=1000, class_weight='balanced', C=1.0, random_state=42, solver='liblinear')
    model.fit(X, y)

    print("Saving model and helper files...")
    joblib.dump(model, os.path.join(MODEL_DIR, "model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.joblib"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))
    
    print(f"✅ Model artifacts saved to: {MODEL_DIR}")

if __name__ == "__main__":
    train_model()