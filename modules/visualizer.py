# modules/visualizer.py
import json
import os
from PIL import Image
from utils.logger import setup_logger

logger = setup_logger(__name__)

def save_metadata(entry, metadata_path="data/generated_metadata.json"):
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    data = []
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = []
    data.append(entry)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved metadata entry for {entry.get('art_path')}")
