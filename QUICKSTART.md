# Quick Start Guide

## Installation (30 seconds)

```bash
cd image_generation_service
pip install -r requirements.txt
```

## Run the Application (10 seconds)

```bash
# Generate with VAE
python3 app.py --model vae

# Generate with Diffusion
python3 app.py --model diffusion --architecture unet

# Text-to-Image
python3 app.py --model diffusion --prompt "A beautiful sunset"

# Save generated images to data directory
python3 app.py --model diffusion --prompt "A beautiful sunset" --save
```

## Run Tests (5 seconds)

```bash
python3 -m unittest discover tests/
```

Expected output: `Ran 38 tests in 0.242s OK`

## What You'll See

The application demonstrates:

1. **Model Information**: Architecture and parameters
2. **Image Generation**: Generated images with shapes
3. **Training Process**: Forward and backward processes (for diffusion)
4. **Data Preparation**: Data preprocessing details

## Example Output

```
📊 Model: Diffusion Model (UNET)

MODEL INFORMATION
  model_type: Diffusion
  architecture: unet
  timesteps: 1000

TEXT-TO-IMAGE GENERATION
📝 Prompt: A beautiful sunset
✅ Generated 1 image(s) from text prompt

DIFFUSION TRAINING DEMONSTRATION
🔄 Forward Process (Noise Addition)
🔄 Backward Process (Denoising)
  Training loss: 1.013683
```

## Available Models

Try different models:

```bash
# VAE
python3 app.py --model vae

# GAN
python3 app.py --model gan

# Auto-regressive
python3 app.py --model autoregressive

# Diffusion with U-Net
python3 app.py --model diffusion --architecture unet

# Diffusion with DiT
python3 app.py --model diffusion --architecture dit
```

## Sampling Methods (Diffusion)

```bash
# DDPM sampling
python3 app.py --model diffusion --sampling-method ddpm

# DDIM sampling (faster)
python3 app.py --model diffusion --sampling-method ddim

# Ancestral sampling
python3 app.py --model diffusion --sampling-method ancestral
```

## Key Features Demonstrated

✅ **VAE**: Variational Autoencoders
✅ **GANs**: Generative Adversarial Networks
✅ **Auto-regressive**: Sequential generation
✅ **Diffusion**: Denoising diffusion models
✅ **Text-to-Image**: Generate from text prompts
✅ **U-Net**: Convolutional diffusion architecture
✅ **DiT**: Diffusion Transformer architecture
✅ **Forward Process**: Noise addition
✅ **Backward Process**: Denoising
✅ **Sampling**: DDPM, DDIM, Ancestral

## Next Steps

- Read [Architecture Documentation](docs/architecture.md)
- See [Usage Guide](docs/usage.md) for more examples
- Explore different models and compare results
