#!/usr/bin/env python3
"""
CarDD YOLO Detector - Main detection class for car damage detection
Uses trained YOLOv11 model with high confidence threshold for reliable detections
"""

import os
import cv2
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
import json
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CarDamageDetector:
    """
    Car Damage Detection using trained YOLOv11 model

    Detects 6 types of car damage:
    - dent
    - scratch
    - crack
    - glass shatter
    - lamp broken
    - tire flat
    """

    # CarDD damage classes
    DAMAGE_CLASSES = [
        'dent',
        'scratch',
        'crack',
        'glass shatter',
        'lamp broken',
        'tire flat'
    ]

    # Color palette for visualization (BGR format for OpenCV)
    COLORS = {
        'dent': (255, 0, 0),          # Red
        'scratch': (255, 165, 0),      # Orange
        'crack': (0, 255, 255),        # Yellow
        'glass shatter': (255, 255, 0), # Cyan
        'lamp broken': (255, 0, 255),   # Magenta
        'tire flat': (128, 0, 128)      # Purple
    }

    def __init__(self,
                 model_path: str = "models/trained.pt",
                 confidence: float = 0.90,
                 device: Optional[str] = None):
        """
        Initialize the Car Damage Detector

        Args:
            model_path: Path to trained YOLO model
            confidence: Confidence threshold for detections (0-1)
            device: Device to run inference on ('cuda', 'cpu', 'mps', or None for auto)
        """
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.device = self._get_device(device)

        # Initialize model
        self.model = self._load_model()

        # Results storage
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        logger.info(f"CarDamageDetector initialized")
        logger.info(f"Model: {self.model_path}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Confidence: {self.confidence}")

    def _get_device(self, device: Optional[str] = None) -> str:
        """Determine the best available device"""
        if device is not None:
            return device

        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _load_model(self) -> YOLO:
        """Load the trained YOLO model"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        try:
            model = YOLO(str(self.model_path))
            model.to(self.device)

            # Verify model classes
            model_names = model.names
            logger.info(f"Model classes: {model_names}")

            return model

        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def detect_image(self,
                    image_path: Union[str, Path],
                    save_results: bool = True,
                    show_image: bool = False) -> Dict:
        """
        Detect damage in a single image

        Args:
            image_path: Path to input image
            save_results: Whether to save annotated image
            show_image: Whether to display image (for interactive use)

        Returns:
            Dictionary with detection results
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Run inference
        results = self.model(image, conf=self.confidence, verbose=False)

        # Process results
        detection_results = self._process_results(results[0], image, image_path.name)

        # Save annotated image
        if save_results:
            annotated_image = self._draw_detections(image.copy(), results[0])
            save_path = self.results_dir / "images" / f"detected_{image_path.name}"
            save_path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(save_path), annotated_image)
            detection_results['saved_image'] = str(save_path)

        # Show image
        if show_image:
            self._show_image(image, results[0])

        return detection_results

    def detect_batch(self,
                    input_dir: Union[str, Path],
                    output_dir: Union[str, Path] = "results/batch",
                    image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp']) -> Dict:
        """
        Process multiple images in a directory

        Args:
            input_dir: Directory containing images
            output_dir: Directory to save results
            image_extensions: Allowed image file extensions

        Returns:
            Summary of batch processing results
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find all images
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_dir.glob(f"*{ext}"))
            image_files.extend(input_dir.glob(f"*{ext.upper()}"))

        if not image_files:
            logger.warning(f"No images found in {input_dir}")
            return {"processed": 0, "results": []}

        batch_results = []
        processed_count = 0

        logger.info(f"Processing {len(image_files)} images...")

        for image_file in image_files:
            try:
                # Detect damage
                result = self.detect_image(image_file, save_results=False, show_image=False)

                # Save annotated image to batch output directory
                image = cv2.imread(str(image_file))
                results = self.model(image, conf=self.confidence, verbose=False)
                annotated_image = self._draw_detections(image, results[0])

                output_path = output_dir / f"detected_{image_file.name}"
                cv2.imwrite(str(output_path), annotated_image)

                result['input_image'] = str(image_file)
                result['output_image'] = str(output_path)
                batch_results.append(result)
                processed_count += 1

                if processed_count % 10 == 0:
                    logger.info(f"Processed {processed_count}/{len(image_files)} images")

            except Exception as e:
                logger.error(f"Error processing {image_file}: {e}")
                continue

        # Save batch results summary
        summary = {
            "processed": processed_count,
            "total_images": len(image_files),
            "timestamp": datetime.now().isoformat(),
            "results": batch_results
        }

        summary_path = output_dir / "batch_results.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Batch processing complete: {processed_count}/{len(image_files)} images")
        return summary

    def detect_camera(self,
                     camera_id: int = 0,
                     save_detections: bool = False) -> None:
        """
        Real-time detection from camera feed

        Args:
            camera_id: Camera device ID (usually 0 for default camera)
            save_detections: Whether to save frames with detections
        """
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        logger.info("Starting real-time detection. Press 'q' to quit, 's' to save frame")

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read from camera")
                    break

                # Run detection
                results = self.model(frame, conf=self.confidence, verbose=False)

                # Draw detections
                annotated_frame = self._draw_detections(frame, results[0])

                # Add info overlay
                self._add_info_overlay(annotated_frame, frame_count)

                # Display frame
                cv2.imshow('CarDD Damage Detection', annotated_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s') and save_detections:
                    save_path = self.results_dir / "camera" / f"frame_{frame_count:06d}.jpg"
                    save_path.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(save_path), annotated_frame)
                    logger.info(f"Saved frame to {save_path}")

                frame_count += 1

        finally:
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera detection stopped")

    def _process_results(self, results, image: np.ndarray, image_name: str) -> Dict:
        """Process YOLO detection results"""
        detections = []

        if results.boxes is not None:
            boxes = results.boxes
            for i, (box, conf, cls) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls)):
                if conf >= self.confidence:
                    # Get coordinates
                    x1, y1, x2, y2 = map(int, box)

                    # Get class info
                    class_id = int(cls)
                    class_name = self.model.names[class_id]
                    confidence = float(conf)

                    detection = {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                        "bbox_normalized": [
                            x1/image.shape[1], y1/image.shape[0],
                            x2/image.shape[1], y2/image.shape[0]
                        ]
                    }
                    detections.append(detection)

        return {
            "image_name": image_name,
            "image_shape": image.shape,
            "detections": detections,
            "detection_count": len(detections),
            "timestamp": datetime.now().isoformat()
        }

    def _draw_detections(self, image: np.ndarray, results) -> np.ndarray:
        """Draw detection results on image"""
        if results.boxes is not None:
            boxes = results.boxes
            for box, conf, cls in zip(boxes.xyxy, boxes.conf, boxes.cls):
                if conf >= self.confidence:
                    # Get coordinates
                    x1, y1, x2, y2 = map(int, box)

                    # Get class info
                    class_id = int(cls)
                    class_name = self.model.names[class_id]
                    confidence = float(conf)

                    # Get color
                    color = self.COLORS.get(class_name, (255, 255, 255))

                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                    # Draw label
                    label = f"{class_name}: {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

                    # Label background
                    cv2.rectangle(image,
                                (x1, y1 - label_size[1] - 10),
                                (x1 + label_size[0], y1),
                                color, -1)

                    # Label text
                    cv2.putText(image, label, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return image

    def _add_info_overlay(self, image: np.ndarray, frame_count: int) -> None:
        """Add information overlay to image"""
        # Add frame counter
        cv2.putText(image, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Add confidence threshold
        cv2.putText(image, f"Confidence: {self.confidence:.2f}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Add instructions
        cv2.putText(image, "Press 'q' to quit, 's' to save", (10, image.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def _show_image(self, image: np.ndarray, results) -> None:
        """Display image with detections"""
        annotated_image = self._draw_detections(image.copy(), results)

        cv2.imshow('CarDD Detection', annotated_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            "model_path": str(self.model_path),
            "model_size": f"{self.model_path.stat().st_size / (1024*1024):.1f} MB",
            "device": self.device,
            "classes": self.model.names,
            "confidence_threshold": self.confidence
        }

    def set_confidence(self, confidence: float) -> None:
        """Update confidence threshold"""
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        self.confidence = confidence
        logger.info(f"Confidence threshold updated to {confidence}")


def main():
    """Demo usage of CarDamageDetector"""
    try:
        # Initialize detector
        detector = CarDamageDetector(confidence=0.90)

        # Print model info
        info = detector.get_model_info()
        print("=== CarDD Damage Detector ===")
        for key, value in info.items():
            print(f"{key}: {value}")

        print(f"\nDetector ready! Use the following scripts:")
        print(f"- Single image: python inference_demo.py")
        print(f"- Batch processing: python batch_inference.py")
        print(f"- Camera detection: python camera_detection.py")

    except Exception as e:
        logger.error(f"Error initializing detector: {e}")


if __name__ == "__main__":
    main()