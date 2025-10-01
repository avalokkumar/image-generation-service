"""
Data preparation for image generation.

Handles data loading, preprocessing, and augmentation for training.
"""

from typing import Dict, Any, Tuple
import numpy as np


class DataPreparation:
    """
    Data preparation for image generation models.
    
    Handles:
    - Image loading and preprocessing
    - Normalization
    - Augmentation
    - Text-image pair preparation for T2I
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize data preparation.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.image_size = config.get("data", {}).get("image_size", 64)
        self.channels = config.get("data", {}).get("channels", 3)
        self.normalize = config.get("data", {}).get("normalize", True)
    
    def load_image(self, image_path: str = None) -> np.ndarray:
        """
        Load and preprocess image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image
        """
        # Simulated image loading
        image = np.random.rand(self.channels, self.image_size, self.image_size)
        
        if self.normalize:
            image = self.normalize_image(image)
        
        return image
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [-1, 1] range.
        
        Args:
            image: Input image
            
        Returns:
            Normalized image
        """
        return (image - 0.5) * 2.0
    
    def denormalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Denormalize image from [-1, 1] to [0, 1].
        
        Args:
            image: Normalized image
            
        Returns:
            Denormalized image
        """
        return (image / 2.0) + 0.5
    
    def augment_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation.
        
        Args:
            image: Input image
            
        Returns:
            Augmented image
        """
        # Simulated augmentation (flip, rotate, etc.)
        if np.random.rand() > 0.5:
            image = np.flip(image, axis=2)  # Horizontal flip
        
        return image
    
    def prepare_text_image_pair(self, image_path: str = None, caption: str = "") -> Tuple[np.ndarray, str]:
        """
        Prepare text-image pair for T2I training.
        
        Args:
            image_path: Path to image
            caption: Text caption
            
        Returns:
            Tuple of (image, caption)
        """
        image = self.load_image(image_path)
        return image, caption
    
    def create_batch(self, batch_size: int) -> np.ndarray:
        """
        Create a batch of images.
        
        Args:
            batch_size: Number of images in batch
            
        Returns:
            Batch of images
        """
        images = []
        for _ in range(batch_size):
            image = self.load_image()
            images.append(image)
        
        return np.array(images)
    
    def get_info(self) -> Dict[str, Any]:
        """Get data preparation information."""
        return {
            "image_size": self.image_size,
            "channels": self.channels,
            "normalize": self.normalize,
            "description": "Data preparation for image generation models"
        }
