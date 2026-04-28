import os

def create_required_folders():
    folders = [
        "data/raw",
        "data/processed",
        "models",
        "outputs/reports",
        "outputs/predictions",
        "outputs/visuals",
        "images",
        "docs"
    ]

    for folder in folders:
        os.makedirs(folder, exist_ok=True)

    print("All required folders are ready.")