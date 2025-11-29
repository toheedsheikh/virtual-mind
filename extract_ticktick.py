from ticktick.oauth2 import OAuth2
from ticktick.api import TickTickClient
import json
import sys
from dotenv import load_dotenv
import os

# --- 1. CONFIGURATION ---
load_dotenv()

CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")
REDIRECT_URI = "http://127.0.0.1:8080" 

# !!! FILL THESE IN !!!
# NOTE: If you use Google/Facebook Login, you MUST go to TickTick Settings -> Account
# and set a password. Use that password here.
USERNAME = os.getenv("EMAIL")
PASSWORD = os.getenv("PASSWORD")

def main():
    print("🔄 Connecting to TickTick...")

    # 1. Authenticate
    try:
        auth_client = OAuth2(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, redirect_uri=REDIRECT_URI)
        client = TickTickClient(USERNAME, PASSWORD, auth_client)
        print("✅ Login Successful! Downloading ALL data (Tasks, Notes, History)...")
    except Exception as e:
        print("\n❌ LOGIN FAILED")
        print("---------------------------------------------------")
        print("If you use Google/Apple Sign-in, you need to set a password.")
        print("1. Go to TickTick.com -> Settings -> Account -> Password")
        print("2. Create a password there.")
        print("3. Update the 'PASSWORD' field in this script.")
        print("---------------------------------------------------")
        print(f"Error details: {e}")
        sys.exit(1)

    # 2. Fetch Data
    state = client.state
    tasks = state['tasks']
    projects = {p['id']: p['name'] for p in state['projects']} # Map ID to Name

    clean_data = []

    # 3. Clean & Format Data
    for task in tasks:
        # --- LOGIC CHANGE: We now keep EVERYTHING (Notes, Completed, Active) ---
        
        # Decode Status
        # 0 = Normal (Active)
        # 2 = Completed
        # -1 = Abandoned/Deleted (Usually not returned, but good to handle)
        status_code = task.get('status')
        status_label = "Active"
        if status_code == 2:
            status_label = "Completed"
        
        # Detect if it's a Note vs Task
        # TickTick notes are often tasks with specific flags or just text content.
        # We will treat them all as "Node" inputs, but capture the 'kind' if available.
        
        item = {
            "id": task['id'],
            "type": "TickTickItem", # Generic type, Graph will decide if it's a Task or Note later
            "title": task['title'],
            "content": task.get('content', ""), # This is where Note text lives
            "status": status_label,
            "project": projects.get(task.get('projectId'), "Inbox"),
            "priority": task.get('priority', 0), # 0=None, 5=High
            "tags": task.get('tags', []),
            "due_date": task.get('dueDate', None),
            "created_time": task.get('createdTime', None),
            "completed_time": task.get('completedTime', None) # Useful for history
        }
        clean_data.append(item)

    # 4. Save to JSON
    filename = "ticktick_all_data.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=4, default=str)

    print(f"🎉 Done! Saved {len(clean_data)} items (Tasks & Notes) to '{filename}'")

if __name__ == "__main__":
    main()