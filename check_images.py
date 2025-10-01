#!/usr/bin/env python
"""
Script to check and display information about generated images.
"""

import os
import sys
from PIL import Image

def check_images(directory):
    """Check all images in the specified directory."""
    print(f"Checking images in: {directory}")
    print("=" * 60)
    
    # Get all image files
    image_files = [f for f in os.listdir(directory) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print("No image files found!")
        return
    
    print(f"Found {len(image_files)} image files:")
    print("-" * 60)
    
    for i, filename in enumerate(sorted(image_files), 1):
        filepath = os.path.join(directory, filename)
        try:
            # Open image and get info
            with Image.open(filepath) as img:
                width, height = img.size
                mode = img.mode
                format_name = img.format
                
                # Get file size
                file_size = os.path.getsize(filepath)
                
                # Extract model type from filename
                model_type = filename.split('_')[0]
                
                print(f"{i}. {filename}")
                print(f"   - Model: {model_type}")
                print(f"   - Format: {format_name}")
                print(f"   - Size: {width}x{height} pixels")
                print(f"   - Mode: {mode}")
                print(f"   - File size: {file_size / 1024:.2f} KB")
                print("-" * 60)
        except Exception as e:
            print(f"{i}. {filename}: ERROR - {str(e)}")
            print("-" * 60)

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    check_images(data_dir)
