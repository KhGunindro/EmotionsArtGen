# modules/emotion_detector.py
from models.emotion_detector import EmotionDetectorModel
from utils.logger import setup_logger
import numpy as np

logger = setup_logger(__name__)

class EmotionDetectorService:
    def __init__(self, model_path="models/fine_tuned_emotion_model"):
        self.model = EmotionDetectorModel(model_path=model_path)

    def infer_text(self, text):
        r = self.model.predict(text)
        # Build a dict for convenient use
        probs = r["probs"]
        label = r["label"]
        top_idx = int(label)
        return {
            "label": top_idx,
            "probs": probs,
            "dominant_emotion": top_idx
        }

    def infer_batch(self, texts):
        out = []
        for t in texts:
            out.append(self.infer_text(t))
        return out
