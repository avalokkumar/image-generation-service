"""Tests for training and sampling components."""

import unittest
import numpy as np
from src.models import DiffusionModel
from src.training import DiffusionTraining
from src.sampling import DiffusionSampling
from src.data import DataPreparation


class TestDiffusionTraining(unittest.TestCase):
    """Test diffusion training."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"diffusion": {"timesteps": 1000, "architecture": "unet"}},
            "data": {"image_size": 64, "channels": 3},
            "diffusion_training": {
                "forward_process": {"beta_start": 0.0001, "beta_end": 0.02},
                "backward_process": {"learning_rate": 0.0001, "batch_size": 4}
            }
        }
    
    def test_initialization(self):
        """Test initialization."""
        model = DiffusionModel(self.config)
        trainer = DiffusionTraining(self.config, model)
        
        self.assertEqual(trainer.learning_rate, 0.0001)
        self.assertEqual(trainer.batch_size, 4)
    
    def test_forward_process_step(self):
        """Test forward process step."""
        model = DiffusionModel(self.config)
        trainer = DiffusionTraining(self.config, model)
        
        image = np.random.rand(3, 64, 64)
        noisy_image, noise = trainer.forward_process_step(image, 500)
        
        self.assertEqual(noisy_image.shape, image.shape)
        self.assertEqual(noise.shape, image.shape)
    
    def test_backward_process_step(self):
        """Test backward process step."""
        model = DiffusionModel(self.config)
        trainer = DiffusionTraining(self.config, model)
        
        noisy_image = np.random.rand(3, 64, 64)
        predicted_noise = trainer.backward_process_step(noisy_image, 500)
        
        self.assertEqual(predicted_noise.shape, noisy_image.shape)
    
    def test_compute_loss(self):
        """Test loss computation."""
        model = DiffusionModel(self.config)
        trainer = DiffusionTraining(self.config, model)
        
        predicted = np.random.rand(3, 64, 64)
        actual = np.random.rand(3, 64, 64)
        loss = trainer.compute_loss(predicted, actual)
        
        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(loss, 0.0)
    
    def test_train_step(self):
        """Test training step."""
        model = DiffusionModel(self.config)
        trainer = DiffusionTraining(self.config, model)
        
        images = np.random.rand(4, 3, 64, 64)
        metrics = trainer.train_step(images)
        
        self.assertIn("loss", metrics)
        self.assertIn("batch_size", metrics)
        self.assertEqual(metrics["batch_size"], 4)


class TestDiffusionSampling(unittest.TestCase):
    """Test diffusion sampling."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"diffusion": {"timesteps": 1000, "architecture": "unet"}},
            "data": {"image_size": 64, "channels": 3},
            "diffusion_training": {
                "forward_process": {"beta_start": 0.0001, "beta_end": 0.02}
            },
            "diffusion_sampling": {"num_steps": 10, "guidance_scale": 7.5}
        }
    
    def test_initialization(self):
        """Test initialization."""
        model = DiffusionModel(self.config)
        sampler = DiffusionSampling(self.config, model)
        
        self.assertEqual(sampler.num_steps, 10)
        self.assertEqual(sampler.guidance_scale, 7.5)
    
    def test_ddpm_sample(self):
        """Test DDPM sampling."""
        model = DiffusionModel(self.config)
        sampler = DiffusionSampling(self.config, model)
        
        images = sampler.ddpm_sample(num_samples=1)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))
    
    def test_ddim_sample(self):
        """Test DDIM sampling."""
        model = DiffusionModel(self.config)
        sampler = DiffusionSampling(self.config, model)
        
        images = sampler.ddim_sample(num_samples=1)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))
    
    def test_ancestral_sample(self):
        """Test ancestral sampling."""
        model = DiffusionModel(self.config)
        sampler = DiffusionSampling(self.config, model)
        
        images = sampler.ancestral_sample(num_samples=1)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))
    
    def test_sample_with_method(self):
        """Test sampling with different methods."""
        model = DiffusionModel(self.config)
        sampler = DiffusionSampling(self.config, model)
        
        for method in ["ddpm", "ddim", "ancestral"]:
            images = sampler.sample(num_samples=1, method=method)
            self.assertEqual(images.shape, (1, 3, 64, 64))


class TestDataPreparation(unittest.TestCase):
    """Test data preparation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "data": {"image_size": 64, "channels": 3, "normalize": True}
        }
    
    def test_initialization(self):
        """Test initialization."""
        data_prep = DataPreparation(self.config)
        
        self.assertEqual(data_prep.image_size, 64)
        self.assertEqual(data_prep.channels, 3)
        self.assertTrue(data_prep.normalize)
    
    def test_load_image(self):
        """Test image loading."""
        data_prep = DataPreparation(self.config)
        image = data_prep.load_image()
        
        self.assertEqual(image.shape, (3, 64, 64))
    
    def test_normalize_denormalize(self):
        """Test normalization and denormalization."""
        data_prep = DataPreparation(self.config)
        
        image = np.random.rand(3, 64, 64)
        normalized = data_prep.normalize_image(image)
        denormalized = data_prep.denormalize_image(normalized)
        
        np.testing.assert_array_almost_equal(image, denormalized, decimal=5)
    
    def test_augment_image(self):
        """Test image augmentation."""
        data_prep = DataPreparation(self.config)
        
        image = np.random.rand(3, 64, 64)
        augmented = data_prep.augment_image(image)
        
        self.assertEqual(augmented.shape, image.shape)
    
    def test_create_batch(self):
        """Test batch creation."""
        data_prep = DataPreparation(self.config)
        
        batch = data_prep.create_batch(batch_size=4)
        
        self.assertEqual(batch.shape, (4, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
