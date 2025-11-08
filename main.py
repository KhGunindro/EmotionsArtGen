"""
Example pipeline:
 - collect posts (dummy collector or PRAW)
 - run emotion inference
 - map emotions to visuals
 - generate art (via Stable Diffusion or fallback procedural)
 - save metadata
"""

import os
import json
from modules.data_collector import fetch_reddit_dummy
from modules.art_generator import generate_art
from modules.art_mapper import ArtMapperService
from modules.emotion_detector import EmotionDetectorModel
from utils.logger import setup_logger

logger = setup_logger("main_pipeline")

def run_pipeline(num_posts=10, use_diffusion=True):
    """
    Main pipeline that:
     1. Fetches Reddit posts (dummy or live)
     2. Detects emotion from post titles
     3. Maps emotion → visual parameters
     4. Generates emotion-driven artwork
     5. Saves metadata for all artworks
    """
    # --- Setup ---
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # --- Step 1: Collect data ---
    logger.info("Collecting Reddit posts...")
    df = fetch_reddit_dummy(limit=num_posts)
    titles = df["title"].tolist()

    # --- Step 2: Initialize models ---
    logger.info("Initializing emotion detector...")
    ed = EmotionDetectorModel(model_path="models/fine_tuned_emotion_model/checkpoint-8142")

    logger.info("Initializing art mapper...")
    am = ArtMapperService(mapper_weights_path=None, num_emotions=28)

    all_entries = []

    # --- Step 3: Run processing ---
    for i, title in enumerate(titles):
        logger.info(f"[{i+1}/{len(titles)}] Processing: {title}")
        try:
            # Emotion detection
            pred = ed.predict(title)
            probs = pred["all_probs"]
            dominant_emotion_idx = pred["label"]
            dominant_emotion_name = pred["emotion"]
            confidence = pred["confidence"]

            logger.info(f"  Detected emotion: {dominant_emotion_name} "
                        f"(label: {dominant_emotion_idx}, confidence: {confidence:.3f})")

            # Map emotion → visuals
            visuals = am.map_emotion_probs_to_visuals(probs, dominant_emotion_idx)

            # Generate artwork (using Stable Diffusion or fallback procedural)
            filename = f"outputs/art_{i}.png"
            logger.info(f"  Generating art: {filename}")
            generate_art(dominant_emotion_name, visuals, filename, use_diffusion=use_diffusion)

            # Metadata entry
            entry = {
                "index": i,
                "title": title,
                "dominant_emotion": int(dominant_emotion_idx),
                "emotion_name": dominant_emotion_name,
                "confidence": float(confidence),
                "top_emotions": pred["top_emotions"],
                "visual_params": visuals,
                "art_path": filename
            }
            all_entries.append(entry)
            logger.info(f"  ✅ Completed artwork {i}")

        except Exception as e:
            logger.error(f"  ❌ Error processing title '{title}': {str(e)}")
            continue

    # --- Step 4: Save metadata ---
    metadata_file = "data/generated_metadata.json"
    try:
        if os.path.exists(metadata_file):
            with open(metadata_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, list):
                all_entries = existing_data + all_entries
            else:
                logger.warning("Existing metadata was not a list; creating new metadata file.")
        else:
            logger.info("Creating new metadata file.")

        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(all_entries, f, indent=2, ensure_ascii=False)

        logger.info(f"🎨 Pipeline completed. Generated {len(all_entries)} artworks.")
        logger.info(f"🗂️  Metadata saved to: {metadata_file}")

    except Exception as e:
        logger.error(f"❌ Error saving metadata: {str(e)}")


if __name__ == "__main__":
    run_pipeline(num_posts=8, use_diffusion=True)
