"""Tests for Text-to-Image components."""

import unittest
import numpy as np
from src.t2i import TextEncoder, T2IGenerator
from src.models import DiffusionModel


class TestTextEncoder(unittest.TestCase):
    """Test text encoder."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "t2i": {"max_text_length": 77}
        }
    
    def test_initialization(self):
        """Test initialization."""
        encoder = TextEncoder(self.config)
        self.assertEqual(encoder.max_length, 77)
        self.assertEqual(encoder.embedding_dim, 512)
    
    def test_tokenize(self):
        """Test tokenization."""
        encoder = TextEncoder(self.config)
        tokens = encoder.tokenize("A beautiful sunset")
        
        self.assertEqual(len(tokens), 77)
        self.assertIn("beautiful", tokens)
    
    def test_encode(self):
        """Test encoding."""
        encoder = TextEncoder(self.config)
        embedding = encoder.encode("A beautiful sunset")
        
        self.assertEqual(embedding.shape, (512,))
    
    def test_encode_batch(self):
        """Test batch encoding."""
        encoder = TextEncoder(self.config)
        texts = ["A sunset", "A mountain", "A river"]
        embeddings = encoder.encode_batch(texts)
        
        self.assertEqual(embeddings.shape, (3, 512))


class TestT2IGenerator(unittest.TestCase):
    """Test T2I generator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"diffusion": {"timesteps": 1000, "architecture": "unet"}},
            "data": {"image_size": 64, "channels": 3},
            "t2i": {"max_text_length": 77},
            "diffusion_training": {
                "forward_process": {"beta_start": 0.0001, "beta_end": 0.02}
            },
            "diffusion_sampling": {"num_steps": 50, "guidance_scale": 7.5}
        }
    
    def test_initialization(self):
        """Test initialization."""
        model = DiffusionModel(self.config)
        generator = T2IGenerator(self.config, model)
        
        self.assertIsNotNone(generator.text_encoder)
        self.assertEqual(generator.guidance_scale, 7.5)
    
    def test_generate_from_text(self):
        """Test text-to-image generation."""
        model = DiffusionModel(self.config)
        generator = T2IGenerator(self.config, model)
        
        images = generator.generate_from_text("A beautiful sunset", num_samples=1)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))
    
    def test_generate_batch(self):
        """Test batch generation."""
        model = DiffusionModel(self.config)
        generator = T2IGenerator(self.config, model)
        
        prompts = ["A sunset", "A mountain"]
        images = generator.generate_batch(prompts)
        
        self.assertEqual(images.shape, (2, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
