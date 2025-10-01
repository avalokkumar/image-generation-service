#!/usr/bin/env python
"""
Image Generation Service Application

Demonstrates various image generation models and techniques.
"""

import argparse
import numpy as np
import os
from PIL import Image
from datetime import datetime
from src.models import VAE, GAN, AutoregressiveModel, DiffusionModel
from src.t2i import T2IGenerator
from src.data import DataPreparation
from src.training import DiffusionTraining
from src.sampling import DiffusionSampling
from src.utils import load_config


def save_image(image_array, filename):
    """
    Save a numpy image array to a file.
    
    Args:
        image_array: Numpy array of shape (channels, height, width)
        filename: Output filename
    """
    # Ensure data directory exists
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    # Convert from (C, H, W) to (H, W, C) and scale to 0-255
    image = image_array.transpose(1, 2, 0)  # CHW -> HWC
    image = (image * 0.5 + 0.5) * 255  # Scale from [-1, 1] to [0, 255]
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    # Save using PIL
    pil_image = Image.fromarray(image)
    output_path = os.path.join(data_dir, filename)
    pil_image.save(output_path)
    print(f"✅ Image saved to: {output_path}")
    return output_path

def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Image Generation Service")
    parser.add_argument(
        "--model",
        type=str,
        default="diffusion",
        choices=["vae", "gan", "autoregressive", "diffusion"],
        help="Model type to use"
    )
    parser.add_argument("--prompt", type=str, help="Text prompt for T2I generation")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--architecture", type=str, choices=["unet", "dit"], help="Diffusion architecture")
    parser.add_argument("--sampling-method", type=str, default="ddpm", 
                       choices=["ddpm", "ddim", "ancestral"], help="Sampling method for diffusion")
    parser.add_argument("--save", action="store_true", help="Save generated images to data directory")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override architecture if specified
    if args.architecture:
        config["models"]["diffusion"]["architecture"] = args.architecture
    
    print("=" * 60)
    print("IMAGE GENERATION SERVICE")
    print("=" * 60)
    
    # Initialize model based on type
    if args.model == "vae":
        model = VAE(config)
        print("\n📊 Model: Variational Autoencoder (VAE)")
    elif args.model == "gan":
        model = GAN(config)
        print("\n📊 Model: Generative Adversarial Network (GAN)")
    elif args.model == "autoregressive":
        model = AutoregressiveModel(config)
        print("\n📊 Model: Auto-regressive Model")
    else:  # diffusion
        model = DiffusionModel(config)
        print(f"\n📊 Model: Diffusion Model ({config['models']['diffusion']['architecture'].upper()})")
    
    # Display model info
    print("\n" + "-" * 60)
    print("MODEL INFORMATION")
    print("-" * 60)
    info = model.get_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Text-to-Image generation if prompt provided
    if args.prompt:
        print("\n" + "=" * 60)
        print("TEXT-TO-IMAGE GENERATION")
        print("=" * 60)
        print(f"\n📝 Prompt: {args.prompt}")
        
        t2i_generator = T2IGenerator(config, model)
        images = t2i_generator.generate_from_text(args.prompt, args.num_samples)
        
        print(f"\n✅ Generated {len(images)} image(s) from text prompt")
        print(f"   Image shape: {images[0].shape}")
        
        # Save images if requested
        if args.save:
            print("\n" + "=" * 60)
            print("SAVING IMAGES")
            print("=" * 60)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for i, image in enumerate(images):
                prompt_slug = args.prompt.replace(" ", "_")[:30]
                filename = f"{args.model}_{prompt_slug}_{timestamp}_{i}.png"
                save_image(image, filename)
    else:
        # Regular generation
        print("\n" + "=" * 60)
        print("IMAGE GENERATION")
        print("=" * 60)
        
        if args.model == "diffusion":
            # Use sampling for diffusion
            sampler = DiffusionSampling(config, model)
            print(f"\n🎲 Sampling method: {args.sampling_method.upper()}")
            images = sampler.sample(args.num_samples, method=args.sampling_method)
        else:
            images = model.generate(args.num_samples)
        
        print(f"\n✅ Generated {len(images)} image(s)")
        print(f"   Image shape: {images[0].shape}")
        
        # Save images if requested
        if args.save:
            print("\n" + "=" * 60)
            print("SAVING IMAGES")
            print("=" * 60)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            for i, image in enumerate(images):
                filename = f"{args.model}_{args.sampling_method if args.model == 'diffusion' else ''}_{timestamp}_{i}.png"
                save_image(image, filename)
    
    # Demonstrate diffusion training (if diffusion model)
    if args.model == "diffusion":
        print("\n" + "=" * 60)
        print("DIFFUSION TRAINING DEMONSTRATION")
        print("=" * 60)
        
        trainer = DiffusionTraining(config, model)
        
        print("\n📚 Training Information:")
        training_info = trainer.get_info()
        for key, value in training_info.items():
            if key != "description":
                print(f"  {key}: {value}")
        
        # Demonstrate forward and backward processes
        print("\n🔄 Forward Process (Noise Addition):")
        sample_image = np.random.rand(model.channels, model.image_size, model.image_size)
        timestep = 500
        noisy_image, noise = trainer.forward_process_step(sample_image, timestep)
        print(f"  Added noise at timestep {timestep}")
        print(f"  Noisy image shape: {noisy_image.shape}")
        
        print("\n🔄 Backward Process (Denoising):")
        predicted_noise = trainer.backward_process_step(noisy_image, timestep)
        print(f"  Predicted noise at timestep {timestep}")
        print(f"  Predicted noise shape: {predicted_noise.shape}")
        
        loss = trainer.compute_loss(predicted_noise, noise)
        print(f"  Training loss: {loss:.6f}")
    
    # Data preparation demonstration
    print("\n" + "=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)
    
    data_prep = DataPreparation(config)
    data_info = data_prep.get_info()
    
    print("\n📦 Data Preparation:")
    for key, value in data_info.items():
        if key != "description":
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
