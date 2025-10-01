# Image Generation Service

A comprehensive demonstration of image and video generation concepts including VAE, GANs, Auto-regressive models, and Diffusion models with Text-to-Image (T2I) capabilities.

## Features

### Generative Models

- **VAE (Variational Autoencoders)**: Probabilistic generative models
- **GANs (Generative Adversarial Networks)**: Generator-discriminator framework
- **Auto-regressive Models**: Sequential generation
- **Diffusion Models**: Denoising diffusion probabilistic models

### Text-to-Image (T2I)

- Data preparation for T2I
- Text conditioning mechanisms
- Image generation from text prompts

### Diffusion Components

- **Architectures**: U-Net and DiT (Diffusion Transformers)
- **Training**: Forward process (noise addition) and backward process (denoising)
- **Sampling**: Generating images from noise

## Project Structure

```text
image_generation_service/
├── src/
│   ├── models/          # Generative model implementations
│   ├── t2i/             # Text-to-Image components
│   ├── data/            # Data preparation
│   ├── training/        # Training processes
│   ├── sampling/        # Sampling methods
│   └── utils/           # Utility functions
├── tests/               # Test files
├── docs/                # Documentation
├── app.py               # Main application
├── config.yaml          # Configuration
└── requirements.txt     # Dependencies
```

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Generate image using diffusion model
python app.py --model diffusion --prompt "A beautiful sunset"

# Generate using VAE
python app.py --model vae

# Generate using GAN
python app.py --model gan
```

## License

MIT License