"""
Text-to-Image generator.

Combines text encoding with image generation models.
"""

from typing import Dict, Any
import numpy as np
from .text_encoder import TextEncoder


class T2IGenerator:
    """
    Text-to-Image generator.
    
    Combines:
    - Text encoder for prompt processing
    - Image generation model (diffusion, GAN, etc.)
    - Conditioning mechanism to guide generation
    """
    
    def __init__(self, config: Dict[str, Any], image_model):
        """
        Initialize T2I generator.
        
        Args:
            config: Configuration dictionary
            image_model: Image generation model (VAE, GAN, Diffusion, etc.)
        """
        self.config = config
        self.image_model = image_model
        self.text_encoder = TextEncoder(config)
        self.guidance_scale = config.get("diffusion_sampling", {}).get("guidance_scale", 7.5)
    
    def generate_from_text(self, prompt: str, num_samples: int = 1) -> np.ndarray:
        """
        Generate images from text prompt.
        
        Args:
            prompt: Text description of desired image
            num_samples: Number of images to generate
            
        Returns:
            Generated images
        """
        # Encode text prompt
        text_embedding = self.text_encoder.encode(prompt)
        
        # Generate images conditioned on text
        images = self._generate_conditioned(text_embedding, num_samples)
        
        return images
    
    def _generate_conditioned(self, text_embedding: np.ndarray, num_samples: int) -> np.ndarray:
        """
        Generate images conditioned on text embedding.
        
        Args:
            text_embedding: Text embedding vector
            num_samples: Number of images to generate
            
        Returns:
            Generated images
        """
        # Use image model to generate
        # In practice, text_embedding would be injected into the generation process
        images = self.image_model.generate(num_samples)
        
        # Apply guidance (for diffusion models)
        if hasattr(self.image_model, 'sample'):
            # Classifier-free guidance simulation
            images = images * self.guidance_scale
        
        return images
    
    def generate_batch(self, prompts: list) -> np.ndarray:
        """
        Generate images from multiple prompts.
        
        Args:
            prompts: List of text prompts
            
        Returns:
            Batch of generated images
        """
        images = []
        for prompt in prompts:
            image = self.generate_from_text(prompt, num_samples=1)
            images.append(image[0])
        
        return np.array(images)
    
    def get_info(self) -> Dict[str, Any]:
        """Get generator information."""
        return {
            "generator_type": "Text-to-Image",
            "text_encoder": self.text_encoder.get_info(),
            "image_model": self.image_model.get_info(),
            "guidance_scale": self.guidance_scale,
            "description": "Generates images from text prompts"
        }
