# scripts/recommend.py
import sys
import os
import joblib
import re
import json
import pandas as pd

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'<.*?>|https?://\S+|www\.\S+|[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_json_logins(file_path):
    if not os.path.exists(file_path): return set()
    with open(file_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            return {user['login'] for user in data if user and 'login' in user}
        except (json.JSONDecodeError, TypeError):
            return set()

def recommend(model_dir, repo_name, issue_text):
    # 1. Load the trained model and its helpers
    try:
        model = joblib.load(os.path.join(model_dir, "model.joblib"))
        vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.joblib"))
        le = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    except FileNotFoundError:
        print(f"Error: Model artifacts not found in {model_dir}. Please train the model first.")
        return

    # 2. Define the pool of eligible developers for the given repository
    repo_folder = os.path.join("../data", repo_name.replace("/", "_"))
    if not os.path.exists(repo_folder):
        print(f"Error: Data for repository '{repo_name}' not found. Please run collect_data.py.")
        return

    org_members = load_json_logins(os.path.join(repo_folder, "org_members.json"))
    contributors = load_json_logins(os.path.join(repo_folder, "contributors.json"))
    collaborators = load_json_logins(os.path.join(repo_folder, "collaborators.json"))
    
    project_members = contributors.union(collaborators)
    eligible_developers = project_members.intersection(org_members) if org_members else project_members
    
    if not eligible_developers:
        print(f"No eligible developers found for repository {repo_name}.")
        return

    # 3. Get model's ranked predictions
    cleaned_text = clean_text(issue_text)
    X_new = vectorizer.transform([cleaned_text])
    
    probs = model.predict_proba(X_new)[0]
    all_devs_ranked_indices = probs.argsort()[::-1]
    
    # 4. Filter the ranked list to include only eligible developers
    final_recommendations = []
    for i in all_devs_ranked_indices:
        developer = le.classes_[i]
        if developer in eligible_developers:
            confidence = probs[i]
            final_recommendations.append((developer, confidence))
        if len(final_recommendations) >= 5: # Stop after finding top 5 eligible devs
            break

    # 5. Print the final, filtered list
    print(f"\n--- Top 5 Eligible Developers for '{repo_name}' ---")
    if not final_recommendations:
        print("Could not find any suitable developers from the eligible pool.")
        return

    for rank, (dev, conf) in enumerate(final_recommendations, 1):
        print(f"{rank}. {dev:<20} (Confidence: {conf:.2%})")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python recommend.py <model_name> <owner/repo> \"<issue text>\"")
        print("Example: python recommend.py logistic_regression microsoft/vscode \"Fix login button styling\"")
        sys.exit(1)
        
    model_name = sys.argv[1]
    repo = sys.argv[2]
    text = sys.argv[3]
    model_path = os.path.join("../models", model_name)
    
    recommend(model_path, repo, text)