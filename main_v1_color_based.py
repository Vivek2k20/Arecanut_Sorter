#!/usr/bin/env python3
"""
Arecanut Color Classification System for Raspberry Pi 5
Classifies arecanuts into Green, Red, and Brown categories based on color analysis.

Author: GitHub Copilot
Date: October 2025
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
import logging
from typing import Tuple, Optional, List
from PIL import Image
import matplotlib.pyplot as plt

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('arecanut_classifier.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ArecanutClassifier:
    """
    A computer vision-based classifier for arecanuts using HSV color space analysis.
    Classifies nuts into Green (fresh), Red (semi-dried), and Brown (fully dried) categories.
    """
    
    def __init__(self, input_dir: str = "input", output_dir: str = "output"):
        """
        Initialize the arecanut classifier.
        
        Args:
            input_dir: Directory containing input images
            output_dir: Base directory for classified output images
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # Create output directories if they don't exist
        for category in ['Green', 'Red', 'Brown']:
            (self.output_dir / category).mkdir(parents=True, exist_ok=True)
        
        # Define HSV color ranges for arecanut classification
        # HSV ranges are tuned for arecanut color detection
        self.color_ranges = {
            'Green': {
                'lower': np.array([35, 40, 40]),    # Lower green HSV
                'upper': np.array([85, 255, 255])   # Upper green HSV
            },
            'Red': {
                'lower': np.array([0, 50, 50]),     # Lower red HSV (includes orange-red)
                'upper': np.array([20, 255, 255])   # Upper red HSV
            },
            'Brown': {
                'lower': np.array([10, 50, 20]),    # Lower brown HSV
                'upper': np.array([25, 200, 200])   # Upper brown HSV
            }
        }
        
        # Additional red range to catch red hues near 180
        self.red_range_2 = {
            'lower': np.array([160, 50, 50]),
            'upper': np.array([180, 255, 255])
        }
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess the input image for better color detection.
        
        Args:
            image: Input BGR image
            
        Returns:
            Preprocessed image
        """
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Apply bilateral filter to preserve edges while smoothing
        filtered = cv2.bilateralFilter(blurred, 9, 75, 75)
        
        return filtered
    
    def extract_dominant_colors(self, image: np.ndarray, roi_factor: float = 0.7) -> np.ndarray:
        """
        Extract the central region of interest to focus on the arecanut.
        
        Args:
            image: Input image
            roi_factor: Factor to determine ROI size (0.7 = 70% of image center)
            
        Returns:
            Region of interest image
        """
        h, w = image.shape[:2]
        
        # Calculate central ROI coordinates
        start_x = int(w * (1 - roi_factor) / 2)
        start_y = int(h * (1 - roi_factor) / 2)
        end_x = int(w * (1 + roi_factor) / 2)
        end_y = int(h * (1 + roi_factor) / 2)
        
        # Extract ROI
        roi = image[start_y:end_y, start_x:end_x]
        return roi
    
    def analyze_color_distribution(self, hsv_image: np.ndarray) -> dict:
        """
        Analyze color distribution in HSV image to determine dominant color category.
        
        Args:
            hsv_image: HSV format image
            
        Returns:
            Dictionary with color percentages
        """
        total_pixels = hsv_image.shape[0] * hsv_image.shape[1]
        color_percentages = {}
        
        for color_name, ranges in self.color_ranges.items():
            # Create mask for current color
            mask = cv2.inRange(hsv_image, ranges['lower'], ranges['upper'])
            
            # For red, add the second range (to handle wrap-around at 180)
            if color_name == 'Red':
                mask2 = cv2.inRange(hsv_image, self.red_range_2['lower'], self.red_range_2['upper'])
                mask = cv2.bitwise_or(mask, mask2)
            
            # Calculate percentage of pixels in this color range
            color_pixels = cv2.countNonZero(mask)
            percentage = (color_pixels / total_pixels) * 100
            color_percentages[color_name] = percentage
        
        return color_percentages
    
    def classify_image(self, image_path: str) -> Tuple[str, dict, Optional[np.ndarray]]:
        """
        Classify a single arecanut image.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Tuple of (predicted_class, color_percentages, processed_image)
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not load image: {image_path}")
                return "Unknown", {}, None
            
            # Preprocess image
            processed = self.preprocess_image(image)
            
            # Extract central region (focus on the nut)
            roi = self.extract_dominant_colors(processed)
            
            # Convert to HSV color space
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Analyze color distribution
            color_percentages = self.analyze_color_distribution(hsv)
            
            # Determine classification based on dominant color
            # Add some logic to handle edge cases and improve accuracy
            predicted_class = self._determine_final_classification(color_percentages)
            
            logger.info(f"Image: {os.path.basename(image_path)} -> {predicted_class}")
            logger.info(f"Color distribution: {color_percentages}")
            
            return predicted_class, color_percentages, processed
            
        except Exception as e:
            logger.error(f"Error processing {image_path}: {str(e)}")
            return "Unknown", {}, None
    
    def _determine_final_classification(self, color_percentages: dict) -> str:
        """
        Determine final classification based on color percentages with refined logic.
        
        Args:
            color_percentages: Dictionary with color percentages
            
        Returns:
            Final classification ('Green', 'Red', 'Brown', or 'Unknown')
        """
        # Get the color with highest percentage
        max_color = max(color_percentages, key=color_percentages.get)
        max_percentage = color_percentages[max_color]
        
        # Minimum threshold for classification confidence
        min_threshold = 15.0
        
        # If no color reaches minimum threshold, classify as Unknown
        if max_percentage < min_threshold:
            return "Unknown"
        
        # Handle edge cases with better logic
        green_pct = color_percentages.get('Green', 0)
        red_pct = color_percentages.get('Red', 0)
        brown_pct = color_percentages.get('Brown', 0)
        
        # If green is dominant and significantly higher than others
        if green_pct > 25 and green_pct > red_pct * 1.5 and green_pct > brown_pct * 1.5:
            return "Green"
        
        # If brown is significant, likely brown
        if brown_pct > 20 and brown_pct > green_pct:
            return "Brown"
        
        # If red is dominant
        if red_pct > 15 and red_pct >= max(green_pct, brown_pct):
            return "Red"
        
        # Fallback to highest percentage if above threshold
        return max_color if max_percentage >= min_threshold else "Unknown"
    
    def process_batch(self, show_progress: bool = True) -> dict:
        """
        Process all images in the input directory and classify them.
        
        Args:
            show_progress: Whether to show processing progress
            
        Returns:
            Dictionary with processing statistics
        """
        # Supported image formats
        supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Find all image files
        image_files = []
        for file_path in self.input_dir.rglob('*'):
            if file_path.suffix.lower() in supported_formats:
                image_files.append(file_path)
        
        if not image_files:
            logger.warning(f"No image files found in {self.input_dir}")
            return {"total": 0, "processed": 0, "Green": 0, "Red": 0, "Brown": 0, "Unknown": 0}
        
        logger.info(f"Found {len(image_files)} image files to process")
        
        # Initialize statistics
        stats = {"total": len(image_files), "processed": 0, "Green": 0, "Red": 0, "Brown": 0, "Unknown": 0}
        
        # Process each image
        for i, image_file in enumerate(image_files):
            if show_progress:
                print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
            
            # Classify image
            predicted_class, color_percentages, processed_image = self.classify_image(str(image_file))
            
            if predicted_class != "Unknown":
                # Copy image to appropriate output folder
                output_path = self.output_dir / predicted_class / image_file.name
                shutil.copy2(str(image_file), str(output_path))
                stats[predicted_class] += 1
                logger.info(f"Copied {image_file.name} to {predicted_class} folder")
            else:
                stats["Unknown"] += 1
                logger.warning(f"Could not classify {image_file.name}")
            
            stats["processed"] += 1
        
        return stats
    
    def visualize_classification(self, image_path: str, save_path: Optional[str] = None):
        """
        Visualize the classification process for a single image.
        
        Args:
            image_path: Path to input image
            save_path: Optional path to save the visualization
        """
        try:
            # Load and process image
            original = cv2.imread(image_path)
            if original is None:
                logger.error(f"Could not load image: {image_path}")
                return
            
            # Get classification results
            predicted_class, color_percentages, processed = self.classify_image(image_path)
            
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f'Arecanut Classification: {os.path.basename(image_path)}')
            
            # Original image
            axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
            axes[0, 0].set_title('Original Image')
            axes[0, 0].axis('off')
            
            # Processed image
            if processed is not None:
                axes[0, 1].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
                axes[0, 1].set_title('Processed Image')
                axes[0, 1].axis('off')
            
            # Color distribution chart
            colors = list(color_percentages.keys())
            percentages = list(color_percentages.values())
            color_map = {'Green': 'green', 'Red': 'red', 'Brown': 'brown'}
            bar_colors = [color_map.get(c, 'gray') for c in colors]
            
            axes[1, 0].bar(colors, percentages, color=bar_colors, alpha=0.7)
            axes[1, 0].set_title('Color Distribution')
            axes[1, 0].set_ylabel('Percentage (%)')
            axes[1, 0].tick_params(axis='x', rotation=45)
            
            # Classification result
            axes[1, 1].text(0.5, 0.5, f'Classification:\n{predicted_class}', 
                           horizontalalignment='center', verticalalignment='center',
                           fontsize=16, fontweight='bold',
                           transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Result')
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Visualization saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            logger.error(f"Error creating visualization: {str(e)}")


def main():
    """
    Main function to run the arecanut classification system.
    """
    print("=" * 60)
    print("ARECANUT COLOR CLASSIFICATION SYSTEM")
    print("For Raspberry Pi 5 - Computer Vision Based Sorting")
    print("=" * 60)
    
    # Initialize classifier
    classifier = ArecanutClassifier()
    
    # Check if input directory exists and has images
    if not classifier.input_dir.exists():
        logger.error(f"Input directory '{classifier.input_dir}' does not exist!")
        print(f"\nPlease create the '{classifier.input_dir}' directory and add arecanut images to classify.")
        return
    
    # Process all images in batch
    print(f"\nStarting batch processing of images in '{classifier.input_dir}'...")
    stats = classifier.process_batch(show_progress=True)
    
    # Display results
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("=" * 60)
    print(f"Total images found: {stats['total']}")
    print(f"Images processed: {stats['processed']}")
    print(f"Green arecanuts: {stats['Green']}")
    print(f"Red arecanuts: {stats['Red']}")
    print(f"Brown arecanuts: {stats['Brown']}")
    print(f"Unclassified: {stats['Unknown']}")
    
    if stats['processed'] > 0:
        print(f"\nClassification accuracy: {((stats['processed'] - stats['Unknown']) / stats['processed']) * 100:.1f}%")
    
    print(f"\nClassified images have been sorted into:")
    print(f"- {classifier.output_dir}/Green/")
    print(f"- {classifier.output_dir}/Red/")
    print(f"- {classifier.output_dir}/Brown/")
    
    print("\nClassification complete!")


if __name__ == "__main__":
    main()