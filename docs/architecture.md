# Architecture Documentation

## Overview

The Image Generation Service demonstrates various generative models for image and video generation, including VAE, GANs, Auto-regressive models, and Diffusion models with Text-to-Image capabilities.

## Generative Models

### 1. VAE (Variational Autoencoder)

```mermaid
graph LR
    A[Input Image] --> B[Encoder]
    B --> C[Mean μ]
    B --> D[Log Variance σ²]
    C --> E[Reparameterization]
    D --> E
    E --> F[Latent z]
    F --> G[Decoder]
    G --> H[Reconstructed Image]
```

**Key Concepts**:
- Probabilistic latent space
- Reparameterization trick for backpropagation
- KL divergence + reconstruction loss

### 2. GAN (Generative Adversarial Network)

```mermaid
graph TD
    A[Random Noise] --> B[Generator]
    B --> C[Fake Image]
    D[Real Image] --> E[Discriminator]
    C --> E
    E --> F[Real/Fake Score]
    F --> G[Adversarial Loss]
    G --> B
    G --> E
```

**Key Concepts**:
- Minimax game between generator and discriminator
- Generator tries to fool discriminator
- Discriminator learns to distinguish real from fake

### 3. Auto-regressive Models

```mermaid
graph LR
    A[Start] --> B[Pixel 1]
    B --> C[Pixel 2]
    C --> D[Pixel 3]
    D --> E[...]
    E --> F[Pixel N]
```

**Key Concepts**:
- Sequential generation
- Each pixel conditioned on previous pixels
- Examples: PixelCNN, PixelRNN, ImageGPT

### 4. Diffusion Models

```mermaid
graph LR
    A[Clean Image] -->|Forward Process| B[+ Noise]
    B --> C[Noisy Image]
    C -->|Backward Process| D[- Noise]
    D --> E[Denoised Image]
```

**Key Concepts**:
- Forward process: Gradually add noise
- Backward process: Learn to denoise
- Sampling: Generate by denoising pure noise

## Diffusion Architectures

### U-Net Architecture

```
Input → Encoder → Bottleneck → Decoder → Output
         ↓                        ↑
         └────── Skip Connections ─┘
```

**Features**:
- Encoder-decoder structure
- Skip connections preserve spatial information
- Multi-scale processing

### DiT (Diffusion Transformer)

```
Input → Patchify → Transformer Blocks → Unpatchify → Output
```

**Features**:
- Patch-based processing
- Self-attention mechanisms
- Scalable architecture

## Text-to-Image (T2I)

```mermaid
graph LR
    A[Text Prompt] --> B[Text Encoder]
    B --> C[Text Embedding]
    C --> D[Conditioning]
    E[Noise] --> D
    D --> F[Image Generator]
    F --> G[Generated Image]
```

**Components**:
- Text encoder (e.g., CLIP, T5)
- Conditioning mechanism
- Image generation model

## Diffusion Training

### Forward Process

```python
# Add noise to image
noisy_image = sqrt(α_t) * image + sqrt(1 - α_t) * noise
```

**Beta Schedule**: Controls noise addition rate

### Backward Process

```python
# Predict and remove noise
predicted_noise = model(noisy_image, timestep)
denoised = (noisy_image - sqrt(1 - α_t) * predicted_noise) / sqrt(α_t)
```

**Loss**: MSE between predicted and actual noise

## Diffusion Sampling

### DDPM (Original)
- Stochastic sampling
- Add small noise at each step
- High quality but slow

### DDIM (Faster)
- Deterministic sampling
- No added noise
- Faster with fewer steps

### Ancestral Sampling
- Controlled stochasticity
- Balance between quality and speed

## Project Structure

```
image_generation_service/
├── src/
│   ├── models/              # Generative models
│   │   ├── vae.py          # VAE implementation
│   │   ├── gan.py          # GAN implementation
│   │   ├── autoregressive.py # Auto-regressive model
│   │   └── diffusion.py    # Diffusion model
│   ├── t2i/                # Text-to-Image
│   │   ├── text_encoder.py # Text encoding
│   │   └── t2i_generator.py # T2I generation
│   ├── data/               # Data preparation
│   ├── training/           # Training components
│   ├── sampling/           # Sampling methods
│   └── utils/              # Utilities
├── tests/                  # Comprehensive tests
└── docs/                   # Documentation
```

## Key Differences

| Model | Generation | Training | Quality | Speed |
|-------|-----------|----------|---------|-------|
| VAE | Probabilistic | Stable | Good | Fast |
| GAN | Adversarial | Unstable | High | Fast |
| Auto-regressive | Sequential | Stable | High | Slow |
| Diffusion | Iterative | Stable | Very High | Slow |
