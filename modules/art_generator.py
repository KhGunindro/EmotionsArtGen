"""
Art generator that integrates either:
  (1) Stable Diffusion (via diffusers) for realistic art, or
  (2) fallback procedural generator if diffusion is unavailable.
"""
import os
import random
import torch
from utils.logger import setup_logger
from PIL import Image
from io import BytesIO

logger = setup_logger(__name__)

try:
    from diffusers import StableDiffusionPipeline
    DIFFUSION_AVAILABLE = True
except ImportError:
    DIFFUSION_AVAILABLE = False
    logger.warning("diffusers not installed — using procedural fallback art generator.")

# --- Procedural fallback ---
import math
from PIL import ImageDraw, ImageFilter

def hue_to_rgb(h):
    import colorsys
    r,g,b = colorsys.hsv_to_rgb(h, 0.7, 0.95)
    return int(r*255), int(g*255), int(b*255)

def generate_procedural_art(params, out_path, size=(512,512)):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    w, h = size
    img = Image.new("RGB", (w,h), (10,10,10))
    draw = ImageDraw.Draw(img, "RGBA")

    base_color = hue_to_rgb(params.get("color_hue", 0.1))
    texture = params.get("texture", 0.5)
    brush = params.get("brush", 0.5)
    randomness = params.get("randomness", 0.5)

    for _ in range(int(200 + 300*texture)):
        x0, y0 = random.randint(0,w), random.randint(0,h)
        x1, y1 = x0 + random.randint(-100,100), y0 + random.randint(-100,100)
        color = tuple(int(c * (0.5+random.random()*0.5)) for c in base_color)
        draw.line((x0,y0,x1,y1), fill=color+(int(150*randomness),), width=int(1+brush*6))
    img = img.filter(ImageFilter.GaussianBlur(radius=(1-texture)*2))
    img.save(out_path)
    logger.info(f"Saved procedural art to {out_path}")
    return out_path

# --- Diffusion-based generator ---
class DiffusionArtGenerator:
    def __init__(self, model_name="runwayml/stable-diffusion-v1-5", device=None):
        if not DIFFUSION_AVAILABLE:
            raise ImportError("diffusers not installed. Run: pip install diffusers transformers accelerate safetensors")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading Stable Diffusion model {model_name} on {self.device}...")
        self.pipe = StableDiffusionPipeline.from_pretrained(model_name, torch_dtype=torch.float16).to(self.device)

    def generate(self, prompt, out_path, guidance_scale=7.5):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        logger.info(f"Generating art with Stable Diffusion for prompt: {prompt}")
        image = self.pipe(prompt, guidance_scale=guidance_scale).images[0]
        image.save(out_path)
        logger.info(f"Saved diffusion art to {out_path}")
        return out_path

# --- Entry point ---
def generate_art(emotion, visuals, out_path, use_diffusion=True):
    """
    emotion: e.g. 'joy', 'anger', etc.
    visuals: dict of params from mapper
    """
    prompt = f"An abstract artistic painting representing {emotion}, evoking feelings of {emotion}, colors inspired by emotional tones."
    if use_diffusion and DIFFUSION_AVAILABLE:
        gen = DiffusionArtGenerator()
        return gen.generate(prompt, out_path)
    else:
        logger.info(f"Using procedural generator for {emotion}.")
        return generate_procedural_art(visuals, out_path)
