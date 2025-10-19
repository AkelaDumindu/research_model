# scripts/preprocess_data.py
import os
import json
import re
import pandas as pd
from glob import glob
from tqdm import tqdm

DATA_DIR = "../data"
OUTPUT_FILE = os.path.join(DATA_DIR, "processed_dataset.csv")

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'<.*?>|https?://\S+|www\.\S+|[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_json_logins(file_path):
    if not os.path.exists(file_path): return set()
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {user['login'] for user in data if user and 'login' in user}
    except (json.JSONDecodeError, TypeError):
        return set()

def create_dataset():
    rows = []
    repo_folders = glob(os.path.join(DATA_DIR, "*_*"))
    if not repo_folders:
        raise SystemExit("Error: No repository data folders found. Run collect_data.py first.")

    print("Starting data preprocessing...")
    for repo_folder in tqdm(repo_folders, desc="Processing Repositories"):
        repo_name = os.path.basename(repo_folder)
        
        # --- FIX: We now define an eligible developer as anyone who is part of the project. ---
        # This is a more relaxed filter suitable for training on public open-source data.
        contributors = load_json_logins(os.path.join(repo_folder, "contributors.json"))
        collaborators = load_json_logins(os.path.join(repo_folder, "collaborators.json"))
        
        # An eligible developer is anyone who has contributed or is a collaborator.
        eligible_developers = contributors.union(collaborators)
        
        # Diagnostic print to help you see what's happening
        # print(f"\nFound {len(eligible_developers)} eligible developers for {repo_name}")
        
        if not eligible_developers: 
            # print(f"Skipping {repo_name} as no eligible developers were found.")
            continue

        issues_path = os.path.join(repo_folder, "issues.json")
        if not os.path.exists(issues_path): continue
        
        with open(issues_path, "r", encoding="utf-8") as f:
            issues = json.load(f)

        for issue in issues:
            assignee = issue.get("assignee")
            # The main filtering condition now only checks if the assignee is a project member.
            if assignee and issue.get("state") == "closed" and assignee in eligible_developers:
                text_raw = f"{issue.get('title', '')} {issue.get('body', '')}"
                rows.append({
                    "repo": repo_name,
                    "text": clean_text(text_raw),
                    "assignee": assignee,
                })
    
    if not rows:
        raise SystemExit("CRITICAL: No processable issues were found even with the relaxed filter. Please check your raw data in the 'data/' folder.")

    df = pd.DataFrame(rows)
    df.dropna(subset=['text', 'assignee'], inplace=True)
    df = df[df['text'].str.len() > 20]

    assignee_counts = df['assignee'].value_counts()
    active_assignees = assignee_counts[assignee_counts >= 10].index
    df_filtered = df[df['assignee'].isin(active_assignees)]

    df_filtered.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Successfully saved processed dataset to: {OUTPUT_FILE}")
    print(f"Total rows: {len(df_filtered)}, Unique developers: {len(active_assignees)}")

if __name__ == "__main__":
    create_dataset()