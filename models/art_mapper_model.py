# models/art_mapper_model.py
import torch
import torch.nn as nn
from utils.logger import setup_logger

logger = setup_logger(__name__)

class EmotionToArtMapper(nn.Module):
    """
    Map the emotion class probabilities (or one-hot) to 5 visual parameters:
    [color_hue (0..1), texture (0..1), brush (0..1), symmetry (0..1), randomness (0..1)]
    """
    def __init__(self, input_dim=28, hidden_dims=(64,32), output_dim=5):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)
        logger.info(f"Initialized EmotionToArtMapper input_dim={input_dim}, output_dim={output_dim}")

    def forward(self, x):
        return self.net(x)
