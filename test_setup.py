#!/usr/bin/env python3
"""
Test script to verify the arecanut classification system setup.
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing package imports...")
    
    try:
        import cv2
        print("✓ OpenCV imported successfully")
        print(f"  OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print("✗ OpenCV import failed:", e)
        return False
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
        print(f"  NumPy version: {np.__version__}")
    except ImportError as e:
        print("✗ NumPy import failed:", e)
        return False
    
    try:
        import PIL
        print("✓ Pillow imported successfully")
        print(f"  Pillow version: {PIL.__version__}")
    except ImportError as e:
        print("✗ Pillow import failed:", e)
        return False
    
    try:
        import matplotlib
        print("✓ Matplotlib imported successfully")
        print(f"  Matplotlib version: {matplotlib.__version__}")
    except ImportError as e:
        print("✗ Matplotlib import failed:", e)
        return False
    
    return True

def test_directories():
    """Test if required directories exist."""
    print("\nTesting directory structure...")
    
    required_dirs = ['input', 'output', 'output/Green', 'output/Red', 'output/Brown']
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"✓ Directory '{dir_path}' exists")
        else:
            print(f"✗ Directory '{dir_path}' missing")
            all_exist = False
    
    return all_exist

def test_classifier():
    """Test if the classifier can be instantiated."""
    print("\nTesting classifier instantiation...")
    
    try:
        from main import ArecanutClassifier
        classifier = ArecanutClassifier()
        print("✓ ArecanutClassifier instantiated successfully")
        
        # Test color ranges
        if hasattr(classifier, 'color_ranges') and len(classifier.color_ranges) == 3:
            print("✓ Color ranges configured correctly")
            for color, ranges in classifier.color_ranges.items():
                print(f"  {color}: {ranges['lower']} to {ranges['upper']}")
        else:
            print("✗ Color ranges not configured properly")
            return False
            
        return True
    except Exception as e:
        print(f"✗ Classifier instantiation failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("ARECANUT CLASSIFICATION SYSTEM - SETUP TEST")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 3
    
    # Test imports
    if test_imports():
        tests_passed += 1
    
    # Test directories
    if test_directories():
        tests_passed += 1
    
    # Test classifier
    if test_classifier():
        tests_passed += 1
    
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("✓ All tests passed! System is ready to use.")
        print("\nTo start classification:")
        print("1. Place arecanut images in the 'input/' folder")
        print("2. Run: python main.py")
    else:
        print("✗ Some tests failed. Please check the issues above.")
        
    print()

if __name__ == "__main__":
    main()