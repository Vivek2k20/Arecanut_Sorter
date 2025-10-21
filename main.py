#!/usr/bin/env python3
"""
Arecanut Classification System Version 2.0 - Machine Learning Based
Advanced ML-powered classification using KNN, SVM, and Random Forest.

Author: Vivek M R
Date: October 2025
Version: 2.0
"""

import os
import sys
from pathlib import Path
import argparse
from ml_classifier import ArecanutMLClassifier
from training_utils import TrainingDataManager

def main():
    """Main function for Version 2.0 ML-based classification."""
    print("=" * 60)
    print("ARECANUT CLASSIFICATION SYSTEM VERSION 2.0")
    print("Machine Learning Based Classification")
    print("=" * 60)
    
    # Create necessary directories
    for dir_name in ['input', 'output/Green', 'output/Red', 'output/Brown', 
                     'training_data/Green', 'training_data/Red', 'training_data/Brown', 'models']:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    
    parser = argparse.ArgumentParser(description='Arecanut ML Classification System V2.0')
    parser.add_argument('--model', choices=['knn', 'svm', 'rf'], default='svm',
                       help='ML model type (default: svm)')
    parser.add_argument('--train', action='store_true', help='Train a new model')
    parser.add_argument('--classify', action='store_true', help='Classify images')
    parser.add_argument('--info', action='store_true', help='Show model info')
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = ArecanutMLClassifier(model_type=args.model)
    
    if args.train:
        print(f"\nTraining {args.model.upper()} model...")
        
        # Check for training data
        data_manager = TrainingDataManager()
        analysis = data_manager.analyze_dataset()
        
        if analysis['total_images'] == 0:
            print("No training data found. Creating synthetic data for demo...")
            data_manager.create_sample_training_data(samples_per_class=30)
        
        # Train model
        results = classifier.train_model(optimize_hyperparameters=False)
        
        if results:
            classifier.save_model(f"arecanut_{args.model}_v2")
            print(f"\n✅ Model trained and saved!")
            print(f"Test Accuracy: {results['test_accuracy']:.3f}")
    
    elif args.classify:
        print(f"\nClassifying with {args.model.upper()} model...")
        
        # Try to load model
        try:
            classifier.load_model(f"arecanut_{args.model}_v2")
        except:
            print("❌ No trained model found. Please train first with --train")
            return
        
        # Classify images
        stats = classifier.predict_batch("input", "output")
        
        if stats['total'] > 0:
            print(f"\nResults:")
            print(f"Green: {stats['Green']}, Red: {stats['Red']}, Brown: {stats['Brown']}")
            success_rate = ((stats['processed'] - stats['Unknown']) / stats['processed']) * 100
            print(f"Success rate: {success_rate:.1f}%")
        else:
            print("No images found in input/ folder")
    
    elif args.info:
        try:
            classifier.load_model(f"arecanut_{args.model}_v2")
            info = classifier.get_model_info()
            print(f"\nModel: {info['model_type'].upper()}")
            print(f"Classes: {', '.join(info['classes'])}")
            print(f"Features: {info['n_features']}")
        except:
            print("❌ No trained model found")
    
    else:
        # Interactive mode
        print("\nInteractive Mode - Choose an option:")
        print("1. Train model")
        print("2. Classify images")
        print("3. Show model info")
        print("4. Create demo data")
        
        choice = input("\nSelect option (1-4): ")
        
        if choice == '1':
            # Check for training data first
            data_manager = TrainingDataManager()
            analysis = data_manager.analyze_dataset()
            
            if analysis['total_images'] == 0:
                print("No training data found. Creating synthetic data...")
                data_manager.create_sample_training_data(samples_per_class=30)
            
            print(f"Training {args.model.upper()} model...")
            results = classifier.train_model(optimize_hyperparameters=False)
            
            if results:
                classifier.save_model(f"arecanut_{args.model}_v2")
                print(f"✅ Model trained! Accuracy: {results['test_accuracy']:.3f}")
        
        elif choice == '2':
            try:
                classifier.load_model(f"arecanut_{args.model}_v2")
                stats = classifier.predict_batch("input", "output")
                if stats['total'] > 0:
                    print(f"Results: Green={stats['Green']}, Red={stats['Red']}, Brown={stats['Brown']}")
                else:
                    print("No images found in input/ folder")
            except:
                print("❌ No model found. Train first!")
        
        elif choice == '3':
            try:
                classifier.load_model(f"arecanut_{args.model}_v2")
                info = classifier.get_model_info()
                print(f"Model: {info['model_type'].upper()}, Features: {info['n_features']}")
            except:
                print("❌ No model found")
        
        elif choice == '4':
            data_manager = TrainingDataManager()
            data_manager.create_sample_training_data(samples_per_class=20)
            print("✅ Demo training data created in training_data/ folders")
            
            # Also create demo input images
            from demo_v2 import create_demo_images
            create_demo_images()
            print("✅ Demo input images created in input/ folder")

if __name__ == "__main__":
    main()