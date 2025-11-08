# modules/art_mapper.py
import torch
from models.art_mapper_model import EmotionToArtMapper
from utils.logger import setup_logger
import numpy as np
import random

logger = setup_logger(__name__)

class ArtMapperService:
    def __init__(self, mapper_weights_path=None, num_emotions=28):
        """
        ArtMapperService bridges emotion probabilities → visual art parameters.
        Optionally loads a trained neural mapper; otherwise uses rule-based logic.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.num_emotions = num_emotions
        self.mapper = EmotionToArtMapper(input_dim=num_emotions).to(self.device)

        if mapper_weights_path:
            try:
                self.mapper.load_state_dict(torch.load(mapper_weights_path, map_location=self.device))
                logger.info(f"✅ Loaded trained mapper weights from {mapper_weights_path}")
                self.trained = True
            except Exception as e:
                logger.warning(f"⚠️ Failed to load mapper weights: {e}")
                self.trained = False
        else:
            self.trained = False
            logger.info("🎨 Using rule-based emotion → art mapper (interpretable mapping).")

        # Define human-readable mappings (used if no trained mapper)
        self.emotion_visual_map = self._build_emotion_visual_map()

    def _build_emotion_visual_map(self):
        """Define intuitive mappings between emotions and procedural art parameters."""
        return {
            "admiration":    {"color_hue": 0.25, "texture": 0.7, "brush": 0.4, "symmetry": 0.5, "randomness": 0.4},
            "amusement":     {"color_hue": 0.12, "texture": 0.9, "brush": 0.8, "symmetry": 0.4, "randomness": 0.9},
            "anger":         {"color_hue": 0.0,  "texture": 0.9, "brush": 0.8, "symmetry": 0.2, "randomness": 0.9},
            "annoyance":     {"color_hue": 0.05, "texture": 0.6, "brush": 0.5, "symmetry": 0.3, "randomness": 0.7},
            "caring":        {"color_hue": 0.35, "texture": 0.7, "brush": 0.5, "symmetry": 0.7, "randomness": 0.3},
            "confusion":     {"color_hue": 0.6,  "texture": 0.4, "brush": 0.4, "symmetry": 0.2, "randomness": 0.8},
            "curiosity":     {"color_hue": 0.45, "texture": 0.8, "brush": 0.5, "symmetry": 0.4, "randomness": 0.8},
            "disappointment":{"color_hue": 0.65, "texture": 0.3, "brush": 0.3, "symmetry": 0.6, "randomness": 0.3},
            "disgust":       {"color_hue": 0.33, "texture": 0.6, "brush": 0.5, "symmetry": 0.1, "randomness": 0.8},
            "excitement":    {"color_hue": 0.1,  "texture": 0.9, "brush": 0.9, "symmetry": 0.4, "randomness": 1.0},
            "fear":          {"color_hue": 0.75, "texture": 0.4, "brush": 0.3, "symmetry": 0.6, "randomness": 0.8},
            "gratitude":     {"color_hue": 0.3,  "texture": 0.7, "brush": 0.6, "symmetry": 0.6, "randomness": 0.5},
            "joy":           {"color_hue": 0.15, "texture": 0.9, "brush": 0.7, "symmetry": 0.5, "randomness": 0.8},
            "love":          {"color_hue": 0.95, "texture": 0.8, "brush": 0.6, "symmetry": 0.6, "randomness": 0.4},
            "sadness":       {"color_hue": 0.65, "texture": 0.3, "brush": 0.2, "symmetry": 0.7, "randomness": 0.2},
            "surprise":      {"color_hue": 0.55, "texture": 0.9, "brush": 0.7, "symmetry": 0.3, "randomness": 0.9},
            "neutral":       {"color_hue": 0.55, "texture": 0.5, "brush": 0.5, "symmetry": 0.5, "randomness": 0.5}
        }

    def map_emotion_probs_to_visuals(self, probs, dominant_idx=None):
        """
        Convert emotion probabilities (and optionally dominant index) to visual art parameters.
        If trained mapper is available, use it; otherwise use interpretable rule-based mapping.
        """
        if self.trained:
            # Use trained model
            arr = torch.tensor(probs, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.mapper(arr).cpu().numpy()[0]
            params = {
                "color_hue": float(out[0]),
                "texture": float(out[1]),
                "brush": float(out[2]),
                "symmetry": float(out[3]),
                "randomness": float(out[4])
            }
            logger.debug(f"Mapped via trained model: {params}")
            return params
        else:
            # Rule-based mapping (emotion-driven procedural art)
            emotion_names = list(self.emotion_visual_map.keys())
            if dominant_idx is not None and dominant_idx < len(emotion_names):
                dominant_name = emotion_names[dominant_idx]
            else:
                dominant_name = "neutral"

            visuals = self.emotion_visual_map.get(dominant_name, self.emotion_visual_map["neutral"])

            # Add slight randomness for artistic variation
            visuals = {
                k: min(1, max(0, v + random.uniform(-0.05, 0.05)))
                for k, v in visuals.items()
            }

            logger.debug(f"Mapped {dominant_name} → visuals {visuals}")
            return visuals
