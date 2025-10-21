#!/usr/bin/env python3
"""
Feature Extraction Module for Arecanut Classification Version 2.0
Extracts comprehensive features from arecanut images for ML training.

Author: Vivek M R
Date: October 2025
Version: 2.0
"""

import cv2
import numpy as np
from pathlib import Path
import logging
from typing import Tuple, List, Dict, Optional
from skimage import feature, measure
from skimage.feature import local_binary_pattern
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ArecanutFeatureExtractor:
    """
    Comprehensive feature extractor for arecanut images.
    Extracts color, texture, and shape features for machine learning.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (128, 128)):
        """
        Initialize feature extractor.
        
        Args:
            target_size: Target size for image resizing (width, height)
        """
        self.target_size = target_size
        
        # LBP parameters for texture analysis
        self.lbp_radius = 3
        self.lbp_n_points = 8 * self.lbp_radius
        
        # Histogram parameters
        self.hist_bins = 32
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for feature extraction.
        
        Args:
            image: Input BGR image
            
        Returns:
            Preprocessed image
        """
        # Resize image to target size
        resized = cv2.resize(image, self.target_size)
        
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(resized, 9, 75, 75)
        
        return filtered
    
    def extract_color_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract color-based features from image.
        
        Args:
            image: Input BGR image
            
        Returns:
            Color feature vector
        """
        features = []
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Extract histograms for each channel in different color spaces
        for color_space, name in [(rgb, 'RGB'), (hsv, 'HSV'), (lab, 'LAB')]:
            for i in range(3):
                hist = cv2.calcHist([color_space], [i], None, [self.hist_bins], [0, 256])
                hist = hist.flatten() / hist.sum()  # Normalize
                features.extend(hist)
        
        # Color moments (mean, std, skewness) for each channel
        for color_space in [rgb, hsv, lab]:
            for i in range(3):
                channel = color_space[:, :, i].flatten()
                
                # Mean
                features.append(np.mean(channel))
                
                # Standard deviation
                features.append(np.std(channel))
                
                # Skewness (third moment)
                mean_val = np.mean(channel)
                std_val = np.std(channel)
                if std_val > 0:
                    skewness = np.mean(((channel - mean_val) / std_val) ** 3)
                else:
                    skewness = 0
                features.append(skewness)
        
        # Dominant colors analysis
        dominant_colors = self.extract_dominant_colors(image, k=3)
        features.extend(dominant_colors.flatten())
        
        return np.array(features)
    
    def extract_dominant_colors(self, image: np.ndarray, k: int = 3) -> np.ndarray:
        """
        Extract dominant colors using K-means clustering.
        
        Args:
            image: Input image
            k: Number of dominant colors to extract
            
        Returns:
            Dominant colors as RGB values
        """
        try:
            # Reshape image to be a list of pixels
            data = image.reshape((-1, 3))
            data = np.float32(data)
            
            # Apply K-means clustering
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            
            # Convert back to uint8
            centers = np.uint8(centers)
            
            return centers
            
        except Exception as e:
            logger.warning(f"Error extracting dominant colors: {e}")
            return np.zeros((k, 3))
    
    def extract_texture_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract texture features using Local Binary Pattern and other methods.
        
        Args:
            image: Input BGR image
            
        Returns:
            Texture feature vector
        """
        features = []
        
        # Convert to grayscale for texture analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Local Binary Pattern (LBP)
        lbp = local_binary_pattern(gray, self.lbp_n_points, self.lbp_radius, method='uniform')
        lbp_hist = np.histogram(lbp.ravel(), bins=self.lbp_n_points + 2)[0]
        lbp_hist = lbp_hist / lbp_hist.sum()  # Normalize
        features.extend(lbp_hist)
        
        # Haralick texture features (simplified version using GLCM)
        glcm_features = self.extract_glcm_features(gray)
        features.extend(glcm_features)
        
        # Gabor filter responses
        gabor_features = self.extract_gabor_features(gray)
        features.extend(gabor_features)
        
        # Edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        return np.array(features)
    
    def extract_glcm_features(self, gray_image: np.ndarray) -> List[float]:
        """
        Extract Gray Level Co-occurrence Matrix (GLCM) features.
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            GLCM features
        """
        try:
            from skimage.feature import graycomatrix, graycoprops
            
            # Reduce gray levels for computational efficiency
            gray_reduced = (gray_image // 32) * 32
            
            # Calculate GLCM
            distances = [1, 2, 3]
            angles = [0, 45, 90, 135]
            
            features = []
            
            for distance in distances:
                glcm = graycomatrix(gray_reduced, [distance], [0, np.pi/4, np.pi/2, 3*np.pi/4], 
                                 levels=8, symmetric=True, normed=True)
                
                # Extract texture properties
                contrast = graycoprops(glcm, 'contrast').mean()
                dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
                homogeneity = graycoprops(glcm, 'homogeneity').mean()
                energy = graycoprops(glcm, 'energy').mean()
                correlation = graycoprops(glcm, 'correlation').mean()
                
                features.extend([contrast, dissimilarity, homogeneity, energy, correlation])
            
            return features
            
        except Exception as e:
            logger.warning(f"Error extracting GLCM features: {e}")
            return [0.0] * 15  # Return zeros if GLCM extraction fails
    
    def extract_gabor_features(self, gray_image: np.ndarray) -> List[float]:
        """
        Extract Gabor filter features for texture analysis.
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            Gabor features
        """
        features = []
        
        # Define Gabor filter parameters
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, 45, 90, 135]
        
        for freq in frequencies:
            for angle in angles:
                # Create Gabor kernel
                kernel_real, kernel_imag = cv2.getGaborKernel((21, 21), 3, np.radians(angle), 
                                                            2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
                
                # Apply Gabor filter
                filtered_real = cv2.filter2D(gray_image.astype(np.float32), cv2.CV_8UC3, kernel_real)
                filtered_imag = cv2.filter2D(gray_image.astype(np.float32), cv2.CV_8UC3, kernel_imag)
                
                # Calculate magnitude
                magnitude = np.sqrt(filtered_real**2 + filtered_imag**2)
                
                # Statistical features from magnitude
                features.append(np.mean(magnitude))
                features.append(np.std(magnitude))
        
        return features
    
    def extract_shape_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract shape-based features from image.
        
        Args:
            image: Input BGR image
            
        Returns:
            Shape feature vector
        """
        features = []
        
        # Convert to grayscale and create binary mask
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use Otsu's thresholding to create binary image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour (assumed to be the arecanut)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Basic shape features
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Avoid division by zero
            if perimeter > 0:
                # Circularity
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                features.append(circularity)
                
                # Aspect ratio
                x, y, w, h = cv2.boundingRect(largest_contour)
                aspect_ratio = float(w) / h if h > 0 else 0
                features.append(aspect_ratio)
                
                # Extent (ratio of contour area to bounding rectangle area)
                rect_area = w * h
                extent = float(area) / rect_area if rect_area > 0 else 0
                features.append(extent)
                
                # Solidity (ratio of contour area to convex hull area)
                hull = cv2.convexHull(largest_contour)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area if hull_area > 0 else 0
                features.append(solidity)
                
            else:
                features.extend([0, 0, 0, 0])
            
            # Hu moments (7 invariant moments)
            moments = cv2.moments(largest_contour)
            hu_moments = cv2.HuMoments(moments)
            
            # Log transform Hu moments
            for i in range(7):
                if hu_moments[i] != 0:
                    features.append(-np.sign(hu_moments[i]) * np.log10(abs(hu_moments[i])))
                else:
                    features.append(0)
        else:
            # No contours found - add zeros
            features.extend([0] * 11)  # 4 basic + 7 Hu moments
        
        return np.array(features)
    
    def extract_all_features(self, image_path: str) -> Optional[np.ndarray]:
        """
        Extract comprehensive feature vector from an image.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Complete feature vector or None if extraction fails
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not load image: {image_path}")
                return None
            
            # Preprocess
            processed = self.preprocess_image(image)
            
            # Extract different types of features
            color_features = self.extract_color_features(processed)
            texture_features = self.extract_texture_features(processed)
            shape_features = self.extract_shape_features(processed)
            
            # Combine all features
            all_features = np.concatenate([color_features, texture_features, shape_features])
            
            logger.debug(f"Extracted {len(all_features)} features from {image_path}")
            
            return all_features
            
        except Exception as e:
            logger.error(f"Error extracting features from {image_path}: {e}")
            return None
    
    def get_feature_names(self) -> List[str]:
        """
        Get descriptive names for all extracted features.
        
        Returns:
            List of feature names
        """
        names = []
        
        # Color histogram features
        color_spaces = ['RGB', 'HSV', 'LAB']
        channels = ['_0', '_1', '_2']
        
        for space in color_spaces:
            for channel in channels:
                for i in range(self.hist_bins):
                    names.append(f'{space}{channel}_hist_{i}')
        
        # Color moment features
        moments = ['mean', 'std', 'skew']
        for space in color_spaces:
            for channel in channels:
                for moment in moments:
                    names.append(f'{space}{channel}_{moment}')
        
        # Dominant colors
        for i in range(3):  # 3 dominant colors
            for j in range(3):  # RGB values
                names.append(f'dominant_color_{i}_{j}')
        
        # LBP features
        for i in range(self.lbp_n_points + 2):
            names.append(f'lbp_hist_{i}')
        
        # GLCM features
        glcm_props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
        for distance in [1, 2, 3]:
            for prop in glcm_props:
                names.append(f'glcm_{prop}_d{distance}')
        
        # Gabor features
        frequencies = [0.1, 0.3, 0.5]
        angles = [0, 45, 90, 135]
        for freq in frequencies:
            for angle in angles:
                names.append(f'gabor_mean_f{freq}_a{angle}')
                names.append(f'gabor_std_f{freq}_a{angle}')
        
        # Edge density
        names.append('edge_density')
        
        # Shape features
        shape_names = ['circularity', 'aspect_ratio', 'extent', 'solidity'] + \
                     [f'hu_moment_{i}' for i in range(7)]
        names.extend(shape_names)
        
        return names