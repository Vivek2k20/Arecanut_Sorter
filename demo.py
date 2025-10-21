#!/usr/bin/env python3
"""
Example script to demonstrate arecanut classification with sample data.
Creates synthetic test images to show how the classification system works.
"""

import cv2
import numpy as np
import os
from pathlib import Path

def create_sample_arecanut_image(color_type: str, filename: str, size: tuple = (300, 300)):
    """
    Create a synthetic arecanut image for testing purposes.
    
    Args:
        color_type: 'green', 'red', or 'brown'
        filename: Output filename
        size: Image size (width, height)
    """
    # Create base image
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    
    # Define colors in BGR format
    colors = {
        'green': (60, 180, 75),    # Green arecanut
        'red': (50, 50, 200),      # Red arecanut  
        'brown': (45, 85, 139)     # Brown arecanut
    }
    
    color = colors.get(color_type.lower(), (128, 128, 128))
    
    # Create arecanut shape (oval)
    center = (size[0] // 2, size[1] // 2)
    axes = (size[0] // 3, size[1] // 4)
    
    # Fill the oval with base color
    cv2.ellipse(img, center, axes, 0, 0, 360, color, -1)
    
    # Add some texture and variation
    # Random noise for realistic texture
    noise = np.random.randint(-30, 30, size=(size[1], size[0], 3), dtype=np.int16)
    
    # Create mask for the arecanut area
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    
    # Apply noise only to arecanut area
    for i in range(3):
        channel = img[:, :, i].astype(np.int16)
        channel = np.where(mask > 0, channel + noise[:, :, i], channel)
        channel = np.clip(channel, 0, 255)
        img[:, :, i] = channel.astype(np.uint8)
    
    # Add some highlights and shadows for realism
    highlight_color = tuple(min(255, c + 40) for c in color)
    shadow_color = tuple(max(0, c - 40) for c in color)
    
    # Top highlight
    cv2.ellipse(img, (center[0], center[1] - 20), (axes[0] // 2, axes[1] // 3), 0, 0, 360, highlight_color, -1)
    
    # Bottom shadow
    cv2.ellipse(img, (center[0] + 10, center[1] + 30), (axes[0] // 3, axes[1] // 4), 0, 0, 360, shadow_color, -1)
    
    # Blur to make it more natural
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

def create_sample_images():
    """Create sample arecanut images for testing."""
    input_dir = Path("input")
    input_dir.mkdir(exist_ok=True)
    
    print("Creating sample arecanut images...")
    
    # Create sample images of each type
    samples = [
        ("green", "fresh_arecanut_1.jpg"),
        ("green", "fresh_arecanut_2.jpg"), 
        ("red", "semi_dried_arecanut_1.jpg"),
        ("red", "semi_dried_arecanut_2.jpg"),
        ("brown", "dried_arecanut_1.jpg"),
        ("brown", "dried_arecanut_2.jpg")
    ]
    
    for color_type, filename in samples:
        img = create_sample_arecanut_image(color_type, filename)
        filepath = input_dir / filename
        cv2.imwrite(str(filepath), img)
        print(f"✓ Created {filename} ({color_type})")
    
    print(f"\nSample images created in '{input_dir}' folder")
    return len(samples)

def run_demo():
    """Run a complete demonstration of the classification system."""
    print("=" * 60)
    print("ARECANUT CLASSIFICATION DEMO")
    print("=" * 60)
    
    # Create sample images
    num_samples = create_sample_images()
    
    print(f"\nRunning classification on {num_samples} sample images...")
    
    # Import and run the classifier
    try:
        from main import ArecanutClassifier
        
        classifier = ArecanutClassifier()
        stats = classifier.process_batch(show_progress=True)
        
        print("\n" + "=" * 60)
        print("DEMO RESULTS")
        print("=" * 60)
        print(f"Total images processed: {stats['processed']}")
        print(f"Green classified: {stats['Green']}")
        print(f"Red classified: {stats['Red']}")
        print(f"Brown classified: {stats['Brown']}")
        print(f"Unclassified: {stats['Unknown']}")
        
        if stats['processed'] > 0:
            accuracy = ((stats['processed'] - stats['Unknown']) / stats['processed']) * 100
            print(f"Classification accuracy: {accuracy:.1f}%")
        
        print("\nCheck the 'output/' folders to see the sorted results!")
        
    except Exception as e:
        print(f"Error running classification: {e}")

def main():
    """Main demo function."""
    print("This demo creates sample arecanut images and classifies them.")
    print("The samples are synthetic but demonstrate the color classification system.")
    
    response = input("\nWould you like to run the demo? (y/n): ")
    
    if response.lower() in ['y', 'yes']:
        run_demo()
    else:
        print("Demo cancelled. To run manually:")
        print("1. Place real arecanut images in 'input/' folder")
        print("2. Run: python main.py")

if __name__ == "__main__":
    main()