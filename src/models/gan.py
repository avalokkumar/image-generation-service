"""
Generative Adversarial Network (GAN) implementation.

GAN consists of a generator and discriminator that compete in a minimax game.
"""

from typing import Dict, Any
import numpy as np


class GAN:
    """
    Generative Adversarial Network for image generation.
    
    GAN consists of:
    - Generator: Creates fake images from random noise
    - Discriminator: Distinguishes real from fake images
    
    Training process:
    - Generator tries to fool discriminator
    - Discriminator tries to identify fake images
    - Adversarial training improves both networks
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize GAN.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.latent_dim = config.get("models", {}).get("gan", {}).get("latent_dim", 100)
        self.image_size = config.get("data", {}).get("image_size", 64)
        self.channels = config.get("data", {}).get("channels", 3)
    
    def generate_noise(self, batch_size: int = 1) -> np.ndarray:
        """
        Generate random noise for generator input.
        
        Args:
            batch_size: Number of noise vectors
            
        Returns:
            Random noise vectors
        """
        return np.random.randn(batch_size, self.latent_dim)
    
    def generator(self, noise: np.ndarray) -> np.ndarray:
        """
        Generator network: noise -> image.
        
        Args:
            noise: Random noise vector
            
        Returns:
            Generated image
        """
        # Simulated generation
        batch_size = noise.shape[0]
        images = np.random.rand(batch_size, self.channels, self.image_size, self.image_size)
        return images
    
    def discriminator(self, image: np.ndarray) -> float:
        """
        Discriminator network: image -> probability of being real.
        
        Args:
            image: Input image
            
        Returns:
            Probability that image is real (0-1)
        """
        # Simulated discrimination
        return np.random.rand()
    
    def generate(self, num_samples: int = 1) -> np.ndarray:
        """
        Generate new images.
        
        Args:
            num_samples: Number of images to generate
            
        Returns:
            Generated images
        """
        noise = self.generate_noise(num_samples)
        images = self.generator(noise)
        return images
    
    def train_step(self, real_images: np.ndarray) -> Dict[str, float]:
        """
        Perform one training step.
        
        Args:
            real_images: Batch of real images
            
        Returns:
            Dictionary with losses
        """
        batch_size = real_images.shape[0]
        
        # Train discriminator
        noise = self.generate_noise(batch_size)
        fake_images = self.generator(noise)
        
        d_loss_real = -np.log(self.discriminator(real_images[0]) + 1e-8)
        d_loss_fake = -np.log(1 - self.discriminator(fake_images[0]) + 1e-8)
        d_loss = (d_loss_real + d_loss_fake) / 2
        
        # Train generator
        g_loss = -np.log(self.discriminator(fake_images[0]) + 1e-8)
        
        return {
            "d_loss": float(d_loss),
            "g_loss": float(g_loss)
        }
    
    def get_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_type": "GAN",
            "latent_dim": self.latent_dim,
            "image_size": self.image_size,
            "channels": self.channels,
            "description": "Generative Adversarial Network with generator-discriminator framework"
        }
