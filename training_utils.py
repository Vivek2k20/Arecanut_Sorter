#!/usr/bin/env python3
"""
Training utilities for Arecanut Classification System Version 2.0
Provides data augmentation, model evaluation, and training helpers.

Author: Vivek M R
Date: October 2025
Version: 2.0
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import learning_curve
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class TrainingDataManager:
    """
    Manages training data including augmentation, splitting, and validation.
    """
    
    def __init__(self, training_dir: str = "training_data"):
        """
        Initialize training data manager.
        
        Args:
            training_dir: Directory containing training data
        """
        self.training_dir = Path(training_dir)
        self.classes = ['Green', 'Red', 'Brown']
        
    def analyze_dataset(self) -> Dict[str, Dict[str, int]]:
        """
        Analyze the training dataset and provide statistics.
        
        Returns:
            Dataset analysis results
        """
        analysis = {
            'class_counts': {},
            'file_formats': {},
            'total_images': 0,
            'min_images_per_class': float('inf'),
            'max_images_per_class': 0
        }
        
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        print("Analyzing training dataset...")
        print("=" * 50)
        
        for class_name in self.classes:
            class_dir = self.training_dir / class_name
            count = 0
            
            if class_dir.exists():
                for file_path in class_dir.rglob('*'):
                    if file_path.suffix.lower() in supported_formats:
                        count += 1
                        
                        # Track file formats
                        ext = file_path.suffix.lower()
                        analysis['file_formats'][ext] = analysis['file_formats'].get(ext, 0) + 1
            
            analysis['class_counts'][class_name] = count
            analysis['total_images'] += count
            
            if count > 0:
                analysis['min_images_per_class'] = min(analysis['min_images_per_class'], count)
                analysis['max_images_per_class'] = max(analysis['max_images_per_class'], count)
            
            print(f"{class_name}: {count} images")
        
        if analysis['min_images_per_class'] == float('inf'):
            analysis['min_images_per_class'] = 0
        
        print(f"\nTotal images: {analysis['total_images']}")
        print(f"File formats: {dict(analysis['file_formats'])}")
        
        # Check for class imbalance
        if analysis['total_images'] > 0:
            max_count = analysis['max_images_per_class']
            min_count = analysis['min_images_per_class']
            
            if max_count > 0 and min_count > 0:
                imbalance_ratio = max_count / min_count
                print(f"Class imbalance ratio: {imbalance_ratio:.2f}")
                
                if imbalance_ratio > 2.0:
                    print("⚠️  WARNING: Significant class imbalance detected!")
                    print("   Consider adding more images to underrepresented classes")
                    print("   or using data augmentation")
        
        return analysis
    
    def augment_training_data(self, target_count: int = 100, save_augmented: bool = True) -> Dict[str, int]:
        """
        Augment training data to balance classes and increase dataset size.
        
        Args:
            target_count: Target number of images per class
            save_augmented: Whether to save augmented images to disk
            
        Returns:
            Dictionary with augmented image counts per class
        """
        print(f"\nAugmenting training data to {target_count} images per class...")
        
        augmented_counts = {}
        
        for class_name in self.classes:
            class_dir = self.training_dir / class_name
            
            if not class_dir.exists():
                print(f"⚠️  Class directory not found: {class_dir}")
                augmented_counts[class_name] = 0
                continue
            
            # Get existing images
            existing_images = []
            supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
            
            for file_path in class_dir.rglob('*'):
                if file_path.suffix.lower() in supported_formats:
                    existing_images.append(file_path)
            
            current_count = len(existing_images)
            needed_count = max(0, target_count - current_count)
            
            print(f"{class_name}: {current_count} existing, generating {needed_count} augmented")
            
            if needed_count == 0:
                augmented_counts[class_name] = current_count
                continue
            
            # Generate augmented images
            augmented_images = []
            
            for i in range(needed_count):
                # Select random source image
                if existing_images:
                    source_image_path = np.random.choice(existing_images)
                    augmented_image = self._augment_single_image(str(source_image_path))
                    
                    if augmented_image is not None:
                        augmented_images.append(augmented_image)
                        
                        # Save augmented image if requested
                        if save_augmented:
                            aug_filename = f"aug_{i:04d}_{source_image_path.name}"
                            aug_path = class_dir / aug_filename
                            cv2.imwrite(str(aug_path), augmented_image)
            
            augmented_counts[class_name] = current_count + len(augmented_images)
        
        return augmented_counts
    
    def _augment_single_image(self, image_path: str) -> Optional[np.ndarray]:
        """
        Apply random augmentation to a single image.
        
        Args:
            image_path: Path to source image
            
        Returns:
            Augmented image or None if failed
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Apply random augmentations
            augmented = image.copy()
            
            # Random rotation (-15 to +15 degrees)
            if np.random.random() > 0.5:
                angle = np.random.uniform(-15, 15)
                h, w = augmented.shape[:2]
                center = (w // 2, h // 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                augmented = cv2.warpAffine(augmented, matrix, (w, h))
            
            # Random brightness adjustment
            if np.random.random() > 0.5:
                brightness = np.random.uniform(0.8, 1.2)
                augmented = cv2.convertScaleAbs(augmented, alpha=brightness, beta=0)
            
            # Random contrast adjustment
            if np.random.random() > 0.5:
                contrast = np.random.uniform(0.8, 1.2)
                augmented = cv2.convertScaleAbs(augmented, alpha=contrast, beta=0)
            
            # Random horizontal flip
            if np.random.random() > 0.5:
                augmented = cv2.flip(augmented, 1)
            
            # Random Gaussian blur
            if np.random.random() > 0.7:
                kernel_size = np.random.choice([3, 5])
                augmented = cv2.GaussianBlur(augmented, (kernel_size, kernel_size), 0)
            
            # Random noise
            if np.random.random() > 0.7:
                noise = np.random.randint(-10, 10, augmented.shape, dtype=np.int16)
                augmented = np.clip(augmented.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            return augmented
            
        except Exception as e:
            logger.error(f"Error augmenting image {image_path}: {e}")
            return None
    
    def split_training_data(self, test_ratio: float = 0.2, validation_ratio: float = 0.1) -> Dict[str, List[str]]:
        """
        Split training data into train/validation/test sets.
        
        Args:
            test_ratio: Ratio of data for testing
            validation_ratio: Ratio of data for validation
            
        Returns:
            Dictionary with file paths for each split
        """
        splits = {'train': [], 'validation': [], 'test': []}
        
        for class_name in self.classes:
            class_dir = self.training_dir / class_name
            
            if not class_dir.exists():
                continue
            
            # Get all images for this class
            images = []
            supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
            
            for file_path in class_dir.rglob('*'):
                if file_path.suffix.lower() in supported_formats:
                    images.append(str(file_path))
            
            if not images:
                continue
            
            # Shuffle images
            np.random.shuffle(images)
            
            # Calculate split indices
            n_total = len(images)
            n_test = int(n_total * test_ratio)
            n_val = int(n_total * validation_ratio)
            n_train = n_total - n_test - n_val
            
            # Split the data
            splits['test'].extend(images[:n_test])
            splits['validation'].extend(images[n_test:n_test + n_val])
            splits['train'].extend(images[n_test + n_val:])
        
        print(f"Data split:")
        print(f"  Train: {len(splits['train'])} images")
        print(f"  Validation: {len(splits['validation'])} images")
        print(f"  Test: {len(splits['test'])} images")
        
        return splits
    
    def create_sample_training_data(self, samples_per_class: int = 20):
        """
        Create synthetic training data for demonstration purposes.
        
        Args:
            samples_per_class: Number of synthetic samples to create per class
        """
        print(f"Creating {samples_per_class} synthetic training samples per class...")
        
        # Ensure training directories exist
        for class_name in self.classes:
            (self.training_dir / class_name).mkdir(parents=True, exist_ok=True)
        
        # Color definitions for synthetic arecanuts
        colors = {
            'Green': (60, 180, 75),    # Green
            'Red': (50, 50, 200),      # Red
            'Brown': (45, 85, 139)     # Brown
        }
        
        for class_name in self.classes:
            class_dir = self.training_dir / class_name
            base_color = colors[class_name]
            
            for i in range(samples_per_class):
                # Create synthetic arecanut image
                img = self._create_synthetic_arecanut(base_color, size=(150, 200))
                
                # Save image
                filename = f"synthetic_{class_name.lower()}_{i:03d}.jpg"
                filepath = class_dir / filename
                cv2.imwrite(str(filepath), img)
            
            print(f"✅ Created {samples_per_class} synthetic {class_name} samples")
    
    def _create_synthetic_arecanut(self, base_color: Tuple[int, int, int], 
                                 size: Tuple[int, int] = (150, 200)) -> np.ndarray:
        """
        Create a synthetic arecanut image with specified color.
        
        Args:
            base_color: Base BGR color for the arecanut
            size: Image size (width, height)
            
        Returns:
            Synthetic arecanut image
        """
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        
        # Add background color variation
        bg_color = (np.random.randint(200, 255), np.random.randint(200, 255), np.random.randint(200, 255))
        img[:] = bg_color
        
        # Create arecanut shape (oval)
        center = (size[0] // 2 + np.random.randint(-10, 10), 
                 size[1] // 2 + np.random.randint(-10, 10))
        axes = (size[0] // 3 + np.random.randint(-5, 5), 
               size[1] // 4 + np.random.randint(-5, 5))
        
        # Add color variation
        color_variation = tuple(
            max(0, min(255, c + np.random.randint(-30, 30))) 
            for c in base_color
        )
        
        # Draw main shape
        cv2.ellipse(img, center, axes, 0, 0, 360, color_variation, -1)
        
        # Add texture and details
        for _ in range(np.random.randint(3, 8)):
            detail_center = (
                center[0] + np.random.randint(-axes[0]//2, axes[0]//2),
                center[1] + np.random.randint(-axes[1]//2, axes[1]//2)
            )
            detail_axes = (np.random.randint(5, 15), np.random.randint(5, 15))
            detail_color = tuple(
                max(0, min(255, c + np.random.randint(-20, 20))) 
                for c in color_variation
            )
            cv2.ellipse(img, detail_center, detail_axes, 
                       np.random.randint(0, 180), 0, 360, detail_color, -1)
        
        # Add noise for realism
        noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Slight blur
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        return img


class ModelEvaluator:
    """
    Comprehensive model evaluation and analysis tools.
    """
    
    def __init__(self):
        """Initialize model evaluator."""
        pass
    
    def plot_learning_curves(self, classifier, X, y, title: str = "Learning Curves"):
        """
        Plot learning curves to analyze model performance vs training size.
        
        Args:
            classifier: Trained classifier
            X: Feature matrix
            y: Labels
            title: Plot title
        """
        plt.figure(figsize=(12, 8))
        
        # Calculate learning curves
        train_sizes, train_scores, val_scores = learning_curve(
            classifier, X, y, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy'
        )
        
        # Calculate mean and std
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot curves
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training accuracy')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation accuracy')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Accuracy')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def analyze_misclassifications(self, classifier, X_test, y_test, 
                                 image_paths: List[str], class_names: List[str]):
        """
        Analyze misclassified examples to understand model weaknesses.
        
        Args:
            classifier: Trained classifier
            X_test: Test features
            y_test: True test labels
            image_paths: Paths to test images
            class_names: List of class names
        """
        y_pred = classifier.predict(X_test)
        
        # Find misclassified examples
        misclassified_indices = np.where(y_test != y_pred)[0]
        
        print(f"Found {len(misclassified_indices)} misclassified examples out of {len(y_test)}")
        
        if len(misclassified_indices) > 0:
            # Analyze misclassification patterns
            misclass_df = pd.DataFrame({
                'true_label': [class_names[y_test[i]] for i in misclassified_indices],
                'predicted_label': [class_names[y_pred[i]] for i in misclassified_indices],
                'image_path': [image_paths[i] for i in misclassified_indices]
            })
            
            # Count misclassification patterns
            pattern_counts = misclass_df.groupby(['true_label', 'predicted_label']).size()
            
            print("\nMisclassification patterns:")
            for (true_label, pred_label), count in pattern_counts.items():
                print(f"  {true_label} → {pred_label}: {count} examples")
            
            return misclass_df
        
        return pd.DataFrame()


def main():
    """Main function for training utilities."""
    print("ARECANUT TRAINING UTILITIES")
    print("=" * 50)
    
    # Initialize managers
    data_manager = TrainingDataManager()
    evaluator = ModelEvaluator()
    
    while True:
        print("\nTraining Utilities Options:")
        print("1. Analyze training dataset")
        print("2. Create synthetic training data")
        print("3. Augment existing training data")
        print("4. Split training data")
        print("5. Quit")
        
        choice = input("\nSelect option (1-5): ").strip()
        
        if choice == '1':
            data_manager.analyze_dataset()
        
        elif choice == '2':
            samples = int(input("Samples per class (default 20): ") or "20")
            data_manager.create_sample_training_data(samples)
        
        elif choice == '3':
            target = int(input("Target images per class (default 100): ") or "100")
            counts = data_manager.augment_training_data(target)
            print(f"Augmentation complete: {counts}")
        
        elif choice == '4':
            splits = data_manager.split_training_data()
            print("Data split complete")
        
        elif choice == '5':
            break
        
        else:
            print("Invalid option")


if __name__ == "__main__":
    main()