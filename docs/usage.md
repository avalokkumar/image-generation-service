# Usage Guide

## Installation

```bash
cd image_generation_service
pip install -r requirements.txt
```

## Basic Usage

### Generate with VAE

```bash
python app.py --model vae --num-samples 1
```

### Generate with GAN

```bash
python app.py --model gan --num-samples 1
```

### Generate with Auto-regressive Model

```bash
python app.py --model autoregressive --num-samples 1
```

### Generate with Diffusion Model

```bash
# Using U-Net architecture
python app.py --model diffusion --architecture unet --num-samples 1

# Using DiT architecture
python app.py --model diffusion --architecture dit --num-samples 1
```

## Text-to-Image Generation

```bash
# Generate from text prompt
python app.py --model diffusion --prompt "A beautiful sunset over mountains"

# Multiple samples
python app.py --model diffusion --prompt "A cat in a garden" --num-samples 3
```

## Diffusion Sampling Methods

```bash
# DDPM sampling (original)
python app.py --model diffusion --sampling-method ddpm

# DDIM sampling (faster)
python app.py --model diffusion --sampling-method ddim

# Ancestral sampling
python app.py --model diffusion --sampling-method ancestral
```

## Understanding the Output

### VAE Output

```
📊 Model: Variational Autoencoder (VAE)

MODEL INFORMATION
  model_type: VAE
  latent_dim: 128
  image_size: 64
  channels: 3

✅ Generated 1 image(s)
   Image shape: (3, 64, 64)
```

### Diffusion Output

```
📊 Model: Diffusion Model (UNET)

MODEL INFORMATION
  model_type: Diffusion
  architecture: unet
  timesteps: 1000
  beta_schedule: linear (0.0001 to 0.02)

DIFFUSION TRAINING DEMONSTRATION
  Forward Process (Noise Addition)
  Backward Process (Denoising)
  Training loss: 0.123456

✅ Generated 1 image(s)
```

### Text-to-Image Output

```
TEXT-TO-IMAGE GENERATION

📝 Prompt: A beautiful sunset

✅ Generated 1 image(s) from text prompt
   Image shape: (3, 64, 64)
```

## Configuration

Edit `config.yaml` to customize:

### Model Settings

```yaml
models:
  vae:
    latent_dim: 128
  
  gan:
    latent_dim: 100
  
  diffusion:
    architecture: "unet"  # or "dit"
    timesteps: 1000
```

### Diffusion Architecture

```yaml
diffusion_architecture:
  unet:
    channels: [64, 128, 256]
    attention_resolutions: [8, 16]
  
  dit:
    patch_size: 4
    hidden_size: 512
    num_layers: 12
```

### Training Settings

```yaml
diffusion_training:
  forward_process:
    beta_start: 0.0001
    beta_end: 0.02
    schedule: "linear"
  
  backward_process:
    learning_rate: 0.0001
    batch_size: 32
```

### Sampling Settings

```yaml
diffusion_sampling:
  num_steps: 50
  guidance_scale: 7.5
```

## Running Tests

```bash
# Run all tests
python -m unittest discover tests/

# Run specific test file
python -m unittest tests.test_models

# Run with verbose output
python -m unittest discover tests/ -v
```

## Examples

### Example 1: Compare Models

```bash
# VAE
python app.py --model vae

# GAN
python app.py --model gan

# Diffusion
python app.py --model diffusion
```

### Example 2: Compare Architectures

```bash
# U-Net
python app.py --model diffusion --architecture unet

# DiT
python app.py --model diffusion --architecture dit
```

### Example 3: Compare Sampling Methods

```bash
# DDPM
python app.py --model diffusion --sampling-method ddpm

# DDIM
python app.py --model diffusion --sampling-method ddim

# Ancestral
python app.py --model diffusion --sampling-method ancestral
```

### Example 4: Text-to-Image

```bash
# Simple prompt
python app.py --model diffusion --prompt "A sunset"

# Complex prompt
python app.py --model diffusion --prompt "A photorealistic image of a mountain landscape at golden hour"

# Multiple samples
python app.py --model diffusion --prompt "A futuristic city" --num-samples 5
```

## Tips

1. **VAE**: Best for learning latent representations
2. **GAN**: Best for high-quality generation (when stable)
3. **Auto-regressive**: Best for controllable generation
4. **Diffusion**: Best for highest quality images
5. **U-Net**: Standard choice for diffusion
6. **DiT**: Newer, more scalable architecture
7. **DDPM**: Highest quality, slowest
8. **DDIM**: Good balance of quality and speed
9. **Ancestral**: Controlled randomness
