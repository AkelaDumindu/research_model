# scripts/collect_data.py
import os
import json
import time
import logging
from dotenv import load_dotenv
from tqdm import tqdm
from github import Github, GithubException, Auth
from requests.exceptions import ConnectionError, ReadTimeout

# --- Configuration ---
# Set to 0 or None to collect all items.
ISSUE_LIMIT = 200
COMMIT_LIMIT = 200
CONTRIBUTOR_LIMIT = 0 # 0 means no limit

# --- Setup ---
OUTPUT_DIR = "../data"
LOG_FILE = "../collection.log"
REPOS_FILE = "../repos.txt"
ENV_FILE = "../.env"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Configure Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, mode='w'),
        logging.StreamHandler()
    ]
)

# --- GitHub Client Initialization ---
load_dotenv(dotenv_path=ENV_FILE)
TOKEN = os.getenv("GITHUB_TOKEN")
if not TOKEN:
    raise SystemExit("ERROR: GITHUB_TOKEN not found in .env file.")

try:
    auth = Auth.Token(TOKEN)
    g = Github(auth=auth, retry=5, timeout=30)
    user = g.get_user()
    logging.info(f"Successfully authenticated as GitHub user: {user.login}")
except Exception as e:
    raise SystemExit(f"Error authenticating with GitHub API: {e}")

# --- Helper Functions ---
def safe_login(user):
    return user.login if user else None

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def handle_rate_limit():
    try:
        rate_limit = g.get_rate_limit().rate
        if rate_limit.remaining < 20:
            reset_time = rate_limit.reset.timestamp()
            sleep_for = (reset_time - time.time()) + 15
            if sleep_for > 0:
                logging.warning(f"Rate limit low ({rate_limit.remaining} left). Pausing for {sleep_for/60:.2f} minutes.")
                time.sleep(sleep_for)
    except (ConnectionError, ReadTimeout) as e:
        logging.error(f"Network error during rate limit check: {e}. Pausing for 60 seconds.")
        time.sleep(60)

# --- Generic Item Collection Logic ---
def collect_items(repo_name, item_name, method, params, limit, file_path, process_func):
    """A generic function to collect a list of items (issues, commits, etc.)."""
    if os.path.exists(file_path):
        logging.info(f"'{item_name}.json' already exists for {repo_name}. Skipping.")
        return

    logging.info(f"Fetching {item_name} for {repo_name}...")
    data_list = []
    try:
        items = method(**params)
        item_iterator = tqdm(items, desc=f"Collecting {item_name} for {repo_name}")
        
        for i, item in enumerate(item_iterator):
            if limit and i >= limit:
                logging.info(f"Reached limit of {limit} for {item_name}.")
                break
            
            handle_rate_limit()
            item_data = process_func(item)
            if item_data:
                data_list.append(item_data)
            
            if (i + 1) % 100 == 0:
                save_json(data_list, file_path)
    except (ConnectionError, ReadTimeout, GithubException) as e:
        logging.error(f"Could not fully fetch {item_name} for {repo_name}. Error: {e}")
    finally:
        save_json(data_list, file_path)
        logging.info(f"Saved {len(data_list)} items to '{item_name}.json' for {repo_name}.")


# --- Item Processing Functions ---
def process_issue(item):
    if item.raw_data.get('pull_request'): return None
    return {
        "assignee": (item.assignee.login if item.assignee else None),
        "state": item.state, "title": item.title, "body": item.body
    }

def process_commit(item):
    return {"author": safe_login(item.author)}

def process_contributor(item):
    return {"login": safe_login(item)}

def process_collaborator(item):
    return {"login": safe_login(item)}

def process_org_member(item):
    return {"login": safe_login(item)}


# --- Main Logic ---
def collect_repo_data(repo_name):
    logging.info(f"--- Starting data collection for: {repo_name} ---")
    repo_folder = os.path.join(OUTPUT_DIR, repo_name.replace("/", "_"))
    os.makedirs(repo_folder, exist_ok=True)

    try:
        repo = g.get_repo(repo_name)
    except (GithubException, ReadTimeout) as e:
        logging.error(f"Could not access repository {repo_name}. Error: {e}. Skipping.")
        return

    # Define all data collection tasks
    tasks = {
        "issues": (repo.get_issues, {"state": "all"}, ISSUE_LIMIT, process_issue),
        "commits": (repo.get_commits, {}, COMMIT_LIMIT, process_commit),
        "contributors": (repo.get_contributors, {}, CONTRIBUTOR_LIMIT, process_contributor),
        "collaborators": (repo.get_collaborators, {}, 0, process_collaborator),
        "org_members": (repo.organization.get_members, {}, 0, process_org_member) if repo.organization else (None, {}, 0, None)
    }

    for name, (method, params, limit, process_func) in tasks.items():
        if not method: continue
        file_path = os.path.join(repo_folder, f"{name}.json")
        collect_items(repo_name, name, method, params, limit, file_path, process_func)

    logging.info(f"--- Finished data collection for: {repo_name} ---")

if __name__ == "__main__":
    logging.info("Starting GitHub Data Collection Script")
    if not os.path.exists(REPOS_FILE):
        raise SystemExit(f"ERROR: Repository list file not found at '{REPOS_FILE}'.")
    with open(REPOS_FILE, "r") as f:
        repos_to_collect = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    logging.info(f"Found {len(repos_to_collect)} repositories to process.")
    
    for repo_name in repos_to_collect:
        collect_repo_data(repo_name)
    
    logging.info("🎉 All repositories have been processed. Script finished. 🎉")