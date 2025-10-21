#!/usr/bin/env python3
"""
Camera capture script for Raspberry Pi to capture arecanut images.
This script helps capture images directly from the camera for classification.
"""

import cv2
import os
import time
from datetime import datetime
from pathlib import Path

class ArecanutCamera:
    """Camera interface for capturing arecanut images on Raspberry Pi."""
    
    def __init__(self, save_dir="input"):
        """
        Initialize camera capture.
        
        Args:
            save_dir: Directory to save captured images
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Initialize camera
        self.camera = None
        self.initialize_camera()
    
    def initialize_camera(self):
        """Initialize the camera (USB or Pi Camera)."""
        try:
            # Try Pi Camera first (if available)
            self.camera = cv2.VideoCapture(0)
            
            if not self.camera.isOpened():
                print("Error: Could not open camera")
                return False
            
            # Set camera properties for better image quality
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            
            print("Camera initialized successfully")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def capture_image(self, filename=None):
        """
        Capture a single image.
        
        Args:
            filename: Optional filename, auto-generated if None
            
        Returns:
            Path to saved image or None if failed
        """
        if not self.camera or not self.camera.isOpened():
            print("Camera not available")
            return None
        
        try:
            # Capture frame
            ret, frame = self.camera.read()
            
            if not ret:
                print("Failed to capture image")
                return None
            
            # Generate filename if not provided
            if filename is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"arecanut_{timestamp}.jpg"
            
            # Save image
            filepath = self.save_dir / filename
            cv2.imwrite(str(filepath), frame)
            
            print(f"Image saved: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"Error capturing image: {e}")
            return None
    
    def preview_and_capture(self):
        """
        Show live preview and capture images on keypress.
        
        Controls:
        - SPACE: Capture image
        - 'q': Quit
        """
        if not self.camera or not self.camera.isOpened():
            print("Camera not available")
            return
        
        print("Camera preview started")
        print("Controls:")
        print("- Press SPACE to capture image")
        print("- Press 'q' to quit")
        
        capture_count = 0
        
        try:
            while True:
                # Read frame
                ret, frame = self.camera.read()
                
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Add instructions overlay
                cv2.putText(frame, "SPACE: Capture | Q: Quit", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Captured: {capture_count}", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow('Arecanut Camera - Press SPACE to capture', frame)
                
                # Handle keypress
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' '):  # Space bar
                    filepath = self.capture_image()
                    if filepath:
                        capture_count += 1
                        print(f"Captured image #{capture_count}")
                        
                        # Brief flash effect
                        white_frame = frame.copy()
                        white_frame.fill(255)
                        cv2.imshow('Arecanut Camera - Press SPACE to capture', white_frame)
                        cv2.waitKey(100)
                
                elif key == ord('q'):  # Quit
                    break
        
        except KeyboardInterrupt:
            print("\nCapture interrupted by user")
        
        finally:
            cv2.destroyAllWindows()
            print(f"\nCapture session ended. Total images captured: {capture_count}")
    
    def batch_capture(self, num_images=10, interval=2.0):
        """
        Capture multiple images automatically with intervals.
        
        Args:
            num_images: Number of images to capture
            interval: Interval between captures in seconds
        """
        if not self.camera or not self.camera.isOpened():
            print("Camera not available")
            return
        
        print(f"Starting batch capture: {num_images} images with {interval}s intervals")
        print("Position arecanuts and press ENTER to start...")
        input()
        
        captured = 0
        
        for i in range(num_images):
            print(f"Capturing image {i+1}/{num_images}...")
            
            filepath = self.capture_image()
            if filepath:
                captured += 1
            
            if i < num_images - 1:  # Don't wait after last image
                print(f"Next capture in {interval} seconds...")
                time.sleep(interval)
        
        print(f"\nBatch capture complete. {captured}/{num_images} images captured successfully.")
    
    def __del__(self):
        """Clean up camera resources."""
        if self.camera:
            self.camera.release()
            cv2.destroyAllWindows()


def main():
    """Main camera application."""
    print("=" * 60)
    print("ARECANUT CAMERA CAPTURE")
    print("For Raspberry Pi Camera System")
    print("=" * 60)
    
    camera = ArecanutCamera()
    
    while True:
        print("\nCapture Options:")
        print("1. Live preview and manual capture")
        print("2. Batch capture (automatic)")
        print("3. Single capture")
        print("4. Quit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            camera.preview_and_capture()
        
        elif choice == '2':
            try:
                num = int(input("Number of images to capture (default 10): ") or "10")
                interval = float(input("Interval between captures in seconds (default 2.0): ") or "2.0")
                camera.batch_capture(num, interval)
            except ValueError:
                print("Invalid input. Using default values.")
                camera.batch_capture()
        
        elif choice == '3':
            filepath = camera.capture_image()
            if filepath:
                print("Image captured successfully!")
        
        elif choice == '4':
            break
        
        else:
            print("Invalid option. Please try again.")
    
    print("Camera application closed.")


if __name__ == "__main__":
    # Check if running on Raspberry Pi or if camera is available
    try:
        import cv2
        # Test camera availability
        test_camera = cv2.VideoCapture(0)
        if test_camera.isOpened():
            test_camera.release()
            main()
        else:
            print("No camera detected. This script requires a connected camera.")
            print("For Raspberry Pi: Enable camera in raspi-config")
            print("For USB camera: Ensure camera is connected and recognized")
    except ImportError:
        print("OpenCV not installed. Please install with: pip install opencv-python")
    except Exception as e:
        print(f"Error: {e}")