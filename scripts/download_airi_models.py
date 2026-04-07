"""Download AIRI pre-trained YOLO models for Balatro entity/UI detection."""

from huggingface_hub import hf_hub_download, list_repo_files
import os

MODELS_DIR = "vision_data/airi_models"
os.makedirs(MODELS_DIR, exist_ok=True)

REPOS = [
    "proj-airi/games-balatro-2024-yolo-entities-detection",
    "proj-airi/games-balatro-2024-yolo-ui-detection",
]

for repo_id in REPOS:
    short_name = repo_id.split("/")[-1]
    print(f"\nFiles in {repo_id}:")
    files = list_repo_files(repo_id)
    for f in files:
        print(f"  {f}")

    for f in files:
        if f.endswith((".pt", ".yaml", ".json", ".txt")):
            print(f"Downloading {f} from {repo_id}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=f,
                local_dir=os.path.join(MODELS_DIR, short_name),
            )

print("\nDone. Check vision_data/airi_models/")
