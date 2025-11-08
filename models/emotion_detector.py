import os
import glob
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils.logger import setup_logger
import numpy as np

logger = setup_logger(__name__)

class EmotionDetectorModel:
    def __init__(self, model_path="models/fine_tuned_emotion_model", device=None):
        # Auto-detect latest checkpoint folder inside the fine-tuned model path
        if os.path.isdir(model_path):
            ckpts = sorted(glob.glob(os.path.join(model_path, "checkpoint-*")))
            if ckpts:
                latest_ckpt = ckpts[-1]
                logger.info(f"Found checkpoints: {ckpts}. Using latest: {latest_ckpt}")
                model_path = latest_ckpt
            else:
                logger.warning(f"No checkpoints found inside {model_path}. Using folder directly.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading emotion model from {model_path} on device {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()
        
        # GoEmotions emotion mapping for the simplified dataset (28 classes)
        self.emotion_labels = [
            'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 
            'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval', 
            'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief', 
            'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization', 
            'relief', 'remorse', 'sadness', 'surprise', 'neutral'
        ]
        
        # Color mapping for emotions
        self.emotion_colors = {
            'admiration': '#1f77b4', 'amusement': '#ff7f0e', 'anger': '#d62728',
            'annoyance': '#9467bd', 'approval': '#2ca02c', 'caring': '#8c564b',
            'confusion': '#e377c2', 'curiosity': '#7f7f7f', 'desire': '#bcbd22',
            'disappointment': '#17becf', 'disapproval': '#aec7e8', 'disgust': '#ffbb78',
            'embarrassment': '#98df8a', 'excitement': '#ff9896', 'fear': '#c5b0d5',
            'gratitude': '#c49c94', 'grief': '#f7b6d2', 'joy': '#c7c7c7',
            'love': '#dbdb8d', 'nervousness': '#9edae5', 'optimism': '#393b79',
            'pride': '#ad494a', 'realization': '#8c6d31', 'relief': '#843c39',
            'remorse': '#d6616b', 'sadness': '#7b4173', 'surprise': '#a55194',
            'neutral': '#000000'
        }

    def get_emotion_name(self, label_idx):
        """Convert numeric label to emotion name"""
        if isinstance(label_idx, (list, np.ndarray)):
            return [self.get_emotion_name(idx) for idx in label_idx]
        if 0 <= label_idx < len(self.emotion_labels):
            return self.emotion_labels[label_idx]
        return 'unknown'

    def get_emotion_color(self, emotion_name):
        """Get color for emotion"""
        return self.emotion_colors.get(emotion_name, '#666666')

    def predict_proba(self, text, topk=None):
        inputs = self.tokenizer(text, truncation=True, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        probs = probs[0]
        if topk:
            idx = np.argsort(probs)[-topk:][::-1]
            return [(int(i), self.get_emotion_name(i), float(probs[i])) for i in idx]
        return probs.tolist()

    def predict(self, text):
        probs = self.predict_proba(text)
        label_idx = int(np.argmax(probs))
        emotion_name = self.get_emotion_name(label_idx)
        
        # Get top 3 emotions for more detailed analysis
        top_emotions = self.predict_proba(text, topk=3)
        
        return {
            "label": label_idx,
            "emotion": emotion_name,
            "confidence": float(probs[label_idx]),
            "color": self.get_emotion_color(emotion_name),
            "all_probs": probs,
            "top_emotions": top_emotions
        }

    def batch_predict(self, texts):
        """Predict emotions for multiple texts"""
        return [self.predict(text) for text in texts]


def test_emotion_detection():
    """Test the emotion detector with sample texts"""
    detector = EmotionDetectorModel()
    
    test_texts = [
        "I'm so happy and excited about this wonderful news!",
        "This is terrible and makes me very angry",
        "I feel so sad and disappointed about what happened",
        "That's interesting, I'm curious to learn more",
        "I'm scared and nervous about the future"
    ]
    
    print("Testing Emotion Detection:")
    print("-" * 50)
    
    for text in test_texts:
        result = detector.predict(text)
        print(f"Text: {text}")
        print(f"Predicted: {result['emotion']} (label: {result['label']})")
        print(f"Confidence: {result['confidence']:.3f}")
        print(f"Top 3: {[(emotion, f'{prob:.3f}') for _, emotion, prob in result['top_emotions']]}")
        print("-" * 30)


if __name__ == "__main__":
    test_emotion_detection()
