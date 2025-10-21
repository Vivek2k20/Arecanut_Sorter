#!/usr/bin/env python3
"""
Machine Learning Classifiers for Arecanut Classification Version 2.0
Implements KNN and SVM classifiers with training and prediction capabilities.

Author: Vivek M R
Date: October 2025
Version: 2.0
"""

import cv2
import numpy as np
import os
import joblib
import pandas as pd
from pathlib import Path
import logging
from typing import Tuple, List, Dict, Optional, Any
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from feature_extractor import ArecanutFeatureExtractor
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ArecanutMLClassifier:
    """
    Machine Learning-based classifier for arecanuts using KNN, SVM, and Random Forest.
    Supports training, evaluation, and prediction with comprehensive feature extraction.
    """
    
    def __init__(self, model_type: str = 'svm', training_dir: str = "training_data", 
                 models_dir: str = "models"):
        """
        Initialize ML classifier.
        
        Args:
            model_type: Type of classifier ('knn', 'svm', 'rf')
            training_dir: Directory containing training images
            models_dir: Directory to save/load trained models
        """
        self.model_type = model_type.lower()
        self.training_dir = Path(training_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Initialize feature extractor
        self.feature_extractor = ArecanutFeatureExtractor()
        
        # Initialize components
        self.classifier = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.classes = ['Green', 'Red', 'Brown']
        
        # Model hyperparameters
        self.model_params = {
            'knn': {
                'n_neighbors': 5,
                'weights': 'distance',
                'metric': 'euclidean'
            },
            'svm': {
                'C': 1.0,
                'kernel': 'rbf',
                'gamma': 'scale',
                'probability': True
            },
            'rf': {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'random_state': 42
            }
        }
        
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """Initialize the classifier based on model type."""
        if self.model_type == 'knn':
            self.classifier = KNeighborsClassifier(**self.model_params['knn'])
        elif self.model_type == 'svm':
            self.classifier = SVC(**self.model_params['svm'])
        elif self.model_type == 'rf':
            self.classifier = RandomForestClassifier(**self.model_params['rf'])
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        logger.info(f"Initialized {self.model_type.upper()} classifier")
    
    def load_training_data(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Load and extract features from training images.
        
        Returns:
            Tuple of (features, labels, image_paths)
        """
        features = []
        labels = []
        image_paths = []
        
        # Supported image formats
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        logger.info("Loading training data...")
        
        for class_name in self.classes:
            class_dir = self.training_dir / class_name
            
            if not class_dir.exists():
                logger.warning(f"Training directory not found: {class_dir}")
                continue
            
            # Find all image files in class directory
            image_files = []
            for file_path in class_dir.rglob('*'):
                if file_path.suffix.lower() in supported_formats:
                    image_files.append(file_path)
            
            logger.info(f"Found {len(image_files)} images for class '{class_name}'")
            
            # Extract features from each image
            for image_file in image_files:
                feature_vector = self.feature_extractor.extract_all_features(str(image_file))
                
                if feature_vector is not None:
                    features.append(feature_vector)
                    labels.append(class_name)
                    image_paths.append(str(image_file))
                else:
                    logger.warning(f"Failed to extract features from {image_file}")
        
        if not features:
            raise ValueError("No training data found! Please add images to training_data folders.")
        
        features_array = np.array(features)
        labels_array = np.array(labels)
        
        logger.info(f"Loaded {len(features)} training samples with {features_array.shape[1]} features each")
        logger.info(f"Class distribution: {dict(zip(*np.unique(labels_array, return_counts=True)))}")
        
        return features_array, labels_array, image_paths
    
    def train_model(self, test_size: float = 0.2, optimize_hyperparameters: bool = True) -> Dict[str, Any]:
        """
        Train the ML model with the training data.
        
        Args:
            test_size: Fraction of data to use for testing
            optimize_hyperparameters: Whether to perform hyperparameter optimization
            
        Returns:
            Training results and metrics
        """
        logger.info("Starting model training...")
        
        # Load training data
        X, y, image_paths = self.load_training_data()
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Hyperparameter optimization
        if optimize_hyperparameters:
            logger.info("Optimizing hyperparameters...")
            best_params = self._optimize_hyperparameters(X_train_scaled, y_train)
            
            # Update classifier with best parameters
            if self.model_type == 'knn':
                self.classifier = KNeighborsClassifier(**best_params)
            elif self.model_type == 'svm':
                self.classifier = SVC(**best_params)
            elif self.model_type == 'rf':
                self.classifier = RandomForestClassifier(**best_params)
        
        # Train the model
        logger.info("Training the classifier...")
        self.classifier.fit(X_train_scaled, y_train)
        
        # Evaluate on test set
        y_pred = self.classifier.predict(X_test_scaled)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(self.classifier, X_train_scaled, y_train, cv=5)
        
        # Get feature names
        self.feature_names = self.feature_extractor.get_feature_names()
        
        # Prepare results
        results = {
            'test_accuracy': test_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'n_features': X.shape[1],
            'n_samples': X.shape[0],
            'class_distribution': dict(zip(*np.unique(y, return_counts=True))),
            'classification_report': classification_report(
                y_test, y_pred, target_names=self.label_encoder.classes_
            ),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        logger.info(f"Training completed. Test accuracy: {test_accuracy:.3f}")
        logger.info(f"Cross-validation: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        return results
    
    def _optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Optimize hyperparameters using grid search.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Best hyperparameters
        """
        param_grids = {
            'knn': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan', 'minkowski']
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            },
            'rf': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10]
            }
        }
        
        param_grid = param_grids[self.model_type]
        
        # Ensure probability=True for SVM
        if self.model_type == 'svm':
            param_grid['probability'] = [True]
        
        grid_search = GridSearchCV(
            self.classifier, param_grid, cv=3, scoring='accuracy', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.3f}")
        
        return grid_search.best_params_
    
    def save_model(self, model_name: Optional[str] = None):
        """
        Save the trained model and preprocessing components.
        
        Args:
            model_name: Custom model name, auto-generated if None
        """
        if self.classifier is None:
            raise ValueError("No trained model to save. Train the model first.")
        
        if model_name is None:
            model_name = f"arecanut_{self.model_type}_classifier"
        
        model_path = self.models_dir / f"{model_name}.joblib"
        
        # Save all components
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'classes': self.classes
        }
        
        joblib.dump(model_data, model_path)
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_name: str):
        """
        Load a trained model.
        
        Args:
            model_name: Name of the model file (without .joblib extension)
        """
        model_path = self.models_dir / f"{model_name}.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_data = joblib.load(model_path)
        
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']
        self.classes = model_data['classes']
        
        logger.info(f"Model loaded from {model_path}")
    
    def predict_image(self, image_path: str) -> Tuple[str, Dict[str, float]]:
        """
        Predict the class of a single image.
        
        Args:
            image_path: Path to the image to classify
            
        Returns:
            Tuple of (predicted_class, class_probabilities)
        """
        if self.classifier is None:
            raise ValueError("No trained model available. Train or load a model first.")
        
        # Extract features
        features = self.feature_extractor.extract_all_features(image_path)
        
        if features is None:
            return "Unknown", {}
        
        # Preprocess features
        features_scaled = self.scaler.transform([features])
        
        # Predict
        prediction = self.classifier.predict(features_scaled)[0]
        predicted_class = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get probabilities if available
        probabilities = {}
        if hasattr(self.classifier, 'predict_proba'):
            proba = self.classifier.predict_proba(features_scaled)[0]
            for i, class_name in enumerate(self.label_encoder.classes_):
                probabilities[class_name] = float(proba[i])
        
        return predicted_class, probabilities
    
    def predict_batch(self, input_dir: str, output_dir: str = "output") -> Dict[str, Any]:
        """
        Predict classes for all images in a directory.
        
        Args:
            input_dir: Directory containing images to classify
            output_dir: Base directory for sorted output
            
        Returns:
            Batch prediction results
        """
        if self.classifier is None:
            raise ValueError("No trained model available. Train or load a model first.")
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        
        # Create output directories
        for class_name in self.classes:
            (output_path / class_name).mkdir(parents=True, exist_ok=True)
        
        # Find all images
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = []
        for file_path in input_path.rglob('*'):
            if file_path.suffix.lower() in supported_formats:
                image_files.append(file_path)
        
        if not image_files:
            logger.warning(f"No image files found in {input_dir}")
            return {"total": 0, "processed": 0, "Green": 0, "Red": 0, "Brown": 0, "Unknown": 0}
        
        logger.info(f"Processing {len(image_files)} images...")
        
        # Initialize statistics
        stats = {"total": len(image_files), "processed": 0, "Green": 0, "Red": 0, "Brown": 0, "Unknown": 0}
        
        # Process each image
        for i, image_file in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
            
            predicted_class, probabilities = self.predict_image(str(image_file))
            
            if predicted_class != "Unknown":
                # Copy image to appropriate output folder
                import shutil
                output_file = output_path / predicted_class / image_file.name
                shutil.copy2(str(image_file), str(output_file))
                stats[predicted_class] += 1
                
                logger.info(f"Classified {image_file.name} as {predicted_class}")
                if probabilities:
                    logger.debug(f"Probabilities: {probabilities}")
            else:
                stats["Unknown"] += 1
                logger.warning(f"Could not classify {image_file.name}")
            
            stats["processed"] += 1
        
        return stats
    
    def visualize_results(self, results: Dict[str, Any], save_path: Optional[str] = None):
        """
        Visualize training results and model performance.
        
        Args:
            results: Results from model training
            save_path: Optional path to save the visualization
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Arecanut ML Classification Results - {self.model_type.upper()}', fontsize=16)
        
        # Confusion matrix
        cm = results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.label_encoder.classes_,
                    yticklabels=self.label_encoder.classes_, ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_ylabel('True Label')
        axes[0, 0].set_xlabel('Predicted Label')
        
        # Class distribution
        class_dist = results['class_distribution']
        axes[0, 1].bar(class_dist.keys(), class_dist.values(), color=['green', 'red', 'brown'])
        axes[0, 1].set_title('Training Data Distribution')
        axes[0, 1].set_ylabel('Number of Samples')
        
        # Performance metrics
        metrics = [
            f"Test Accuracy: {results['test_accuracy']:.3f}",
            f"CV Mean: {results['cv_mean']:.3f}",
            f"CV Std: {results['cv_std']:.3f}",
            f"Features: {results['n_features']}",
            f"Samples: {results['n_samples']}"
        ]
        
        axes[1, 0].text(0.1, 0.5, '\n'.join(metrics), fontsize=12, 
                       verticalalignment='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Performance Metrics')
        axes[1, 0].axis('off')
        
        # Feature importance (if available)
        if hasattr(self.classifier, 'feature_importances_'):
            # For Random Forest
            importances = self.classifier.feature_importances_
            indices = np.argsort(importances)[-20:]  # Top 20 features
            
            axes[1, 1].barh(range(len(indices)), importances[indices])
            axes[1, 1].set_yticks(range(len(indices)))
            if self.feature_names:
                axes[1, 1].set_yticklabels([self.feature_names[i] for i in indices])
            axes[1, 1].set_title('Top 20 Feature Importances')
            axes[1, 1].set_xlabel('Importance')
        else:
            axes[1, 1].text(0.5, 0.5, 'Feature importance\nnot available for\nthis classifier', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Feature Importance')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        else:
            plt.show()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Model information dictionary
        """
        if self.classifier is None:
            return {"status": "No model loaded"}
        
        info = {
            "model_type": self.model_type,
            "classes": self.classes,
            "n_features": len(self.feature_names) if self.feature_names else "Unknown",
            "parameters": self.classifier.get_params(),
            "feature_extractor": {
                "target_size": self.feature_extractor.target_size,
                "hist_bins": self.feature_extractor.hist_bins,
                "lbp_radius": self.feature_extractor.lbp_radius
            }
        }
        
        return info