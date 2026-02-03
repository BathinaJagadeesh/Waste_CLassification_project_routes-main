import json
import os
from datetime import datetime
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
GLOBAL_STATS_FILE = APP_DIR / "global_stats.json"
LEADERBOARD_FILE = APP_DIR / "leaderboard.json"
MISCLASSIFICATIONS_FILE = APP_DIR / "misclassifications.json"


def ensure_stats_files():
    for file in [GLOBAL_STATS_FILE, LEADERBOARD_FILE, MISCLASSIFICATIONS_FILE]:
        if not file.exists():
            if file == GLOBAL_STATS_FILE:
                file.write_text(json.dumps({"total_classified": 0, "misclassifications": 0}))
            else:
                file.write_text(json.dumps([]))


def update_global_stats(classified_increment=0, misclassification_increment=0):
    ensure_stats_files()
    with open(GLOBAL_STATS_FILE, "r+") as f:
        stats = json.load(f)
        stats["total_classified"] = stats.get("total_classified", 0) + classified_increment
        stats["misclassifications"] = stats.get("misclassifications", 0) + misclassification_increment
        f.seek(0)
        json.dump(stats, f)
        f.truncate()


def log_misclassification(image_name, predicted_label):
    ensure_stats_files()
    entry = {
        "image": image_name,
        "predicted_label": predicted_label,
        "timestamp": datetime.now().isoformat()
    }
    with open(MISCLASSIFICATIONS_FILE, "r+") as f:
        logs = json.load(f)
        logs.append(entry)
        f.seek(0)
        json.dump(logs, f)
        f.truncate()
    update_global_stats(misclassification_increment=1)


def add_to_leaderboard(username, score):
    ensure_stats_files()
    entry = {
        "username": username,
        "score": score,
        "date": datetime.now().strftime("%Y-%m-%d")
    }
    with open(LEADERBOARD_FILE, "r+") as f:
        leaderboard = json.load(f)
        leaderboard.append(entry)
        # Sort by score descending
        leaderboard.sort(key=lambda x: x["score"], reverse=True)
        # Keep top 100 entries
        leaderboard = leaderboard[:100]
        f.seek(0)
        json.dump(leaderboard, f)
        f.truncate()


def get_leaderboard():
    ensure_stats_files()
    with open(LEADERBOARD_FILE, "r") as f:
        return json.load(f)