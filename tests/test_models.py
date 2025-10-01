"""Tests for generative models."""

import unittest
import numpy as np
from src.models import VAE, GAN, AutoregressiveModel, DiffusionModel


class TestVAE(unittest.TestCase):
    """Test VAE model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"vae": {"latent_dim": 128}},
            "data": {"image_size": 64, "channels": 3}
        }
    
    def test_initialization(self):
        """Test VAE initialization."""
        vae = VAE(self.config)
        self.assertEqual(vae.latent_dim, 128)
        self.assertEqual(vae.image_size, 64)
        self.assertEqual(vae.channels, 3)
    
    def test_encode(self):
        """Test encoding."""
        vae = VAE(self.config)
        image = np.random.rand(3, 64, 64)
        mean, log_var = vae.encode(image)
        
        self.assertEqual(mean.shape, (128,))
        self.assertEqual(log_var.shape, (128,))
    
    def test_reparameterize(self):
        """Test reparameterization trick."""
        vae = VAE(self.config)
        mean = np.random.randn(128)
        log_var = np.random.randn(128)
        latent = vae.reparameterize(mean, log_var)
        
        self.assertEqual(latent.shape, (128,))
    
    def test_generate(self):
        """Test image generation."""
        vae = VAE(self.config)
        images = vae.generate(num_samples=2)
        
        self.assertEqual(images.shape, (2, 3, 64, 64))


class TestGAN(unittest.TestCase):
    """Test GAN model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"gan": {"latent_dim": 100}},
            "data": {"image_size": 64, "channels": 3}
        }
    
    def test_initialization(self):
        """Test GAN initialization."""
        gan = GAN(self.config)
        self.assertEqual(gan.latent_dim, 100)
    
    def test_generate_noise(self):
        """Test noise generation."""
        gan = GAN(self.config)
        noise = gan.generate_noise(batch_size=4)
        
        self.assertEqual(noise.shape, (4, 100))
    
    def test_generator(self):
        """Test generator."""
        gan = GAN(self.config)
        noise = gan.generate_noise(2)
        images = gan.generator(noise)
        
        self.assertEqual(images.shape, (2, 3, 64, 64))
    
    def test_discriminator(self):
        """Test discriminator."""
        gan = GAN(self.config)
        image = np.random.rand(3, 64, 64)
        prob = gan.discriminator(image)
        
        self.assertIsInstance(prob, float)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)


class TestAutoregressive(unittest.TestCase):
    """Test auto-regressive model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "data": {"image_size": 64, "channels": 3}
        }
    
    def test_initialization(self):
        """Test initialization."""
        model = AutoregressiveModel(self.config)
        self.assertEqual(model.image_size, 64)
        self.assertEqual(model.channels, 3)
    
    def test_predict_next_pixel(self):
        """Test pixel prediction."""
        model = AutoregressiveModel(self.config)
        context = np.random.rand(3, 10, 10)
        pixel = model.predict_next_pixel(context, (5, 5))
        
        self.assertEqual(pixel.shape, (3,))
    
    def test_generate(self):
        """Test generation."""
        model = AutoregressiveModel(self.config)
        images = model.generate(num_samples=1)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))


class TestDiffusion(unittest.TestCase):
    """Test diffusion model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            "models": {"diffusion": {"timesteps": 1000, "architecture": "unet"}},
            "data": {"image_size": 64, "channels": 3},
            "diffusion_training": {
                "forward_process": {"beta_start": 0.0001, "beta_end": 0.02}
            },
            "diffusion_sampling": {"num_steps": 50}
        }
    
    def test_initialization(self):
        """Test initialization."""
        model = DiffusionModel(self.config)
        self.assertEqual(model.timesteps, 1000)
        self.assertEqual(model.architecture, "unet")
    
    def test_noise_schedule(self):
        """Test noise schedule."""
        model = DiffusionModel(self.config)
        self.assertEqual(len(model.betas), 1000)
        self.assertEqual(len(model.alphas), 1000)
    
    def test_forward_process(self):
        """Test forward process."""
        model = DiffusionModel(self.config)
        image = np.random.rand(3, 64, 64)
        noisy_image, noise = model.forward_process(image, 500)
        
        self.assertEqual(noisy_image.shape, image.shape)
        self.assertEqual(noise.shape, image.shape)
    
    def test_backward_process(self):
        """Test backward process."""
        model = DiffusionModel(self.config)
        noisy_image = np.random.rand(3, 64, 64)
        predicted_noise = model.backward_process(noisy_image, 500)
        
        self.assertEqual(predicted_noise.shape, noisy_image.shape)
    
    def test_sample(self):
        """Test sampling."""
        model = DiffusionModel(self.config)
        images = model.sample(num_samples=1, num_steps=10)
        
        self.assertEqual(images.shape, (1, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
