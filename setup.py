"""Setup script for Image Generation Service."""

from setuptools import setup, find_packages

setup(
    name="image_generation_service",
    version="0.1.0",
    description="Image generation service with VAE, GAN, Auto-regressive, and Diffusion models",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
        "pillow>=10.0.0",
    ],
    python_requires=">=3.8",
    entry_points={
        "console_scripts": [
            "image-gen=app:main",
        ],
    },
)
