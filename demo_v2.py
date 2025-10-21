#!/usr/bin/env python3
"""
Comprehensive demo for Arecanut Classification System Version 2.0
Demonstrates both Version 1.0 (color-based) and Version 2.0 (ML-based) classifiers.

Author: Vivek M R
Date: October 2025
Version: 2.0
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path
import logging
from typing import Dict, Any
import matplotlib.pyplot as plt

# Set up logging for demo
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_demo_images():
    """Create demonstration images for both classifiers."""
    input_dir = Path("input")
    input_dir.mkdir(exist_ok=True)
    
    print("Creating demonstration images...")
    
    # Color definitions for synthetic arecanuts
    colors = {
        'green': (60, 180, 75),    # Fresh green
        'red': (50, 50, 200),      # Semi-dried red
        'brown': (45, 85, 139)     # Fully dried brown
    }
    
    demo_images = []
    
    for i, (color_name, bgr_color) in enumerate(colors.items()):
        for j in range(3):  # 3 images per color
            img = create_synthetic_arecanut(bgr_color, size=(200, 150))
            filename = f"demo_{color_name}_{j+1}.jpg"
            filepath = input_dir / filename
            cv2.imwrite(str(filepath), img)
            demo_images.append(str(filepath))
            print(f"✅ Created {filename}")
    
    return demo_images

def create_synthetic_arecanut(base_color, size=(200, 150)):
    """Create a synthetic arecanut image."""
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    
    # Background
    bg_color = (240, 240, 240)
    img[:] = bg_color
    
    # Arecanut shape (oval)
    center = (size[0] // 2, size[1] // 2)
    axes = (size[0] // 3, size[1] // 4)
    
    # Main shape with slight color variation
    color = tuple(max(0, min(255, c + np.random.randint(-20, 20))) for c in base_color)
    cv2.ellipse(img, center, axes, 0, 0, 360, color, -1)
    
    # Add highlights and shadows
    highlight = tuple(min(255, c + 40) for c in color)
    shadow = tuple(max(0, c - 40) for c in color)
    
    # Top highlight
    cv2.ellipse(img, (center[0], center[1] - 15), (axes[0] // 2, axes[1] // 3), 
                0, 0, 360, highlight, -1)
    
    # Bottom shadow
    cv2.ellipse(img, (center[0] + 5, center[1] + 20), (axes[0] // 3, axes[1] // 4), 
                0, 0, 360, shadow, -1)
    
    # Add some texture noise
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    
    for i in range(3):
        channel = img[:, :, i].astype(np.int16)
        channel = np.where(mask > 0, channel + noise[:, :, i], channel)
        img[:, :, i] = np.clip(channel, 0, 255).astype(np.uint8)
    
    # Slight blur for realism
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    return img

def run_v1_demo():
    """Run Version 1.0 (color-based) classifier demo."""
    print("\n" + "="*60)
    print("RUNNING VERSION 1.0 DEMO (Color-based Classification)")
    print("="*60)
    
    try:
        # Import Version 1.0 classifier
        import sys
        sys.path.append('.')
        
        # We need to temporarily import from the renamed file
        import importlib.util
        spec = importlib.util.spec_from_file_location("main_v1", "main_v1_color_based.py")
        main_v1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(main_v1)
        
        # Initialize V1 classifier
        classifier_v1 = main_v1.ArecanutClassifier()
        
        # Process images
        stats_v1 = classifier_v1.process_batch(show_progress=True)
        
        print(f"\nVersion 1.0 Results:")
        print(f"  Green: {stats_v1['Green']}")
        print(f"  Red: {stats_v1['Red']}")
        print(f"  Brown: {stats_v1['Brown']}")
        print(f"  Unknown: {stats_v1['Unknown']}")
        
        if stats_v1['processed'] > 0:
            accuracy_v1 = ((stats_v1['processed'] - stats_v1['Unknown']) / stats_v1['processed']) * 100
            print(f"  Success Rate: {accuracy_v1:.1f}%")
        
        return stats_v1
        
    except Exception as e:
        print(f"❌ Error running V1 demo: {e}")
        return {}

def run_v2_demo():
    """Run Version 2.0 (ML-based) classifier demo."""
    print("\n" + "="*60)
    print("RUNNING VERSION 2.0 DEMO (ML-based Classification)")
    print("="*60)
    
    try:
        from training_utils import TrainingDataManager
        from main import ArecanutClassificationSystemV2
        
        # Create training data if none exists
        data_manager = TrainingDataManager()
        analysis = data_manager.analyze_dataset()
        
        if analysis['total_images'] == 0:
            print("No training data found. Creating synthetic training data...")
            data_manager.create_sample_training_data(samples_per_class=30)
            print("✅ Synthetic training data created")
        
        # Test different ML models
        model_results = {}
        
        for model_type in ['knn', 'svm', 'rf']:
            print(f"\n--- Testing {model_type.upper()} Model ---")
            
            try:
                # Initialize system
                system = ArecanutClassificationSystemV2(model_type=model_type)
                
                # Train model (without hyperparameter optimization for speed)
                training_results = system.train_new_model(optimize_hyperparameters=False)
                
                if training_results:
                    # Classify demo images
                    stats = system.classify_images(show_probabilities=False)
                    
                    model_results[model_type] = {
                        'training_accuracy': training_results.get('test_accuracy', 0),
                        'cv_score': training_results.get('cv_mean', 0),
                        'classification_stats': stats
                    }
                    
                    print(f"  Training Accuracy: {training_results.get('test_accuracy', 0):.3f}")
                    print(f"  CV Score: {training_results.get('cv_mean', 0):.3f}")
                    
                    if stats:
                        classified = stats['processed'] - stats['Unknown']
                        success_rate = (classified / stats['processed']) * 100 if stats['processed'] > 0 else 0
                        print(f"  Demo Success Rate: {success_rate:.1f}%")
                
            except Exception as e:
                print(f"  ❌ Error with {model_type}: {e}")
                model_results[model_type] = {'error': str(e)}
        
        return model_results
        
    except Exception as e:
        print(f"❌ Error running V2 demo: {e}")
        return {}

def compare_versions(v1_stats, v2_results):
    """Compare results between Version 1.0 and 2.0."""
    print("\n" + "="*60)
    print("VERSION COMPARISON")
    print("="*60)
    
    # Version 1.0 summary
    print(f"Version 1.0 (Color-based):")
    if v1_stats:
        v1_success = ((v1_stats['processed'] - v1_stats['Unknown']) / v1_stats['processed']) * 100 if v1_stats['processed'] > 0 else 0
        print(f"  Success Rate: {v1_success:.1f}%")
        print(f"  Method: HSV color space analysis")
        print(f"  Pros: Fast, no training required, interpretable")
        print(f"  Cons: Limited to color features, sensitive to lighting")
    else:
        print("  Status: Failed to run")
    
    # Version 2.0 summary
    print(f"\nVersion 2.0 (ML-based):")
    if v2_results:
        best_model = None
        best_accuracy = 0
        
        for model_type, results in v2_results.items():
            if 'error' not in results:
                accuracy = results.get('training_accuracy', 0)
                print(f"  {model_type.upper()}: {accuracy:.3f} training accuracy")
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = model_type
            else:
                print(f"  {model_type.upper()}: Failed")
        
        if best_model:
            print(f"  Best Model: {best_model.upper()} ({best_accuracy:.3f})")
        
        print(f"  Method: Comprehensive feature extraction + ML")
        print(f"  Pros: Uses color, texture, and shape features; robust")
        print(f"  Cons: Requires training data, more complex")
    else:
        print("  Status: Failed to run")
    
    # Recommendations
    print(f"\nRecommendations:")
    print(f"  • Use Version 1.0 for quick prototyping and simple setups")
    print(f"  • Use Version 2.0 for production environments with training data")
    print(f"  • Combine both: V1 for fast screening, V2 for final classification")

def main():
    """Main demo function."""
    print("="*60)
    print("ARECANUT CLASSIFICATION SYSTEM COMPREHENSIVE DEMO")
    print("Comparing Version 1.0 (Color-based) vs Version 2.0 (ML-based)")
    print("="*60)
    
    # Create demo images
    demo_images = create_demo_images()
    print(f"Created {len(demo_images)} demonstration images")
    
    # Clear output directories
    output_dir = Path("output")
    for class_dir in ['Green', 'Red', 'Brown']:
        class_path = output_dir / class_dir
        if class_path.exists():
            for file in class_path.glob('*'):
                if file.is_file():
                    file.unlink()
    
    # Run demonstrations
    print(f"\nStarting comprehensive demo...")
    
    # Version 1.0 Demo
    v1_stats = run_v1_demo()
    
    # Clear output for V2
    time.sleep(1)
    for class_dir in ['Green', 'Red', 'Brown']:
        class_path = output_dir / class_dir
        if class_path.exists():
            for file in class_path.glob('*'):
                if file.is_file():
                    file.unlink()
    
    # Version 2.0 Demo
    v2_results = run_v2_demo()
    
    # Compare results
    compare_versions(v1_stats, v2_results)
    
    # Final summary
    print(f"\n" + "="*60)
    print("DEMO COMPLETE")
    print("="*60)
    print(f"Both classification systems have been demonstrated.")
    print(f"Check the output/ folders to see classified results.")
    print(f"Training data is available in training_data/ folders.")
    print(f"Trained models are saved in models/ folder.")
    
    print(f"\nTo use the systems:")
    print(f"  Version 1.0: python main_v1_color_based.py")
    print(f"  Version 2.0: python main.py")
    print(f"  Training Utils: python training_utils.py")

if __name__ == "__main__":
    main()