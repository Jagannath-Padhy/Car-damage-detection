#!/usr/bin/env python3
"""
Single Image Inference Demo for CarDD Damage Detection
Process a single image and display/save results
"""

import argparse
import sys
from pathlib import Path
from yolo_detector import CarDamageDetector

def main():
    parser = argparse.ArgumentParser(description="CarDD Single Image Damage Detection")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--model", default="models/trained.pt", help="Path to trained model")
    parser.add_argument("--confidence", type=float, default=0.90, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save annotated image")
    parser.add_argument("--show", action="store_true", help="Display image")
    parser.add_argument("--output", help="Custom output path for annotated image")

    args = parser.parse_args()

    try:
        # Initialize detector
        print("Initializing CarDD Damage Detector...")
        detector = CarDamageDetector(
            model_path=args.model,
            confidence=args.confidence
        )

        # Display model info
        info = detector.get_model_info()
        print(f"Model: {info['model_path']} ({info['model_size']})")
        print(f"Device: {info['device']}")
        print(f"Confidence: {info['confidence_threshold']}")
        print(f"Classes: {list(info['classes'].values())}")

        # Process image
        print(f"\nProcessing image: {args.image}")
        results = detector.detect_image(
            args.image,
            save_results=args.save,
            show_image=args.show
        )

        # Display results
        print(f"\n=== Detection Results ===")
        print(f"Image: {results['image_name']}")
        print(f"Shape: {results['image_shape']}")
        print(f"Detections: {results['detection_count']}")

        if results['detections']:
            print("\nDetected Damages:")
            for i, detection in enumerate(results['detections'], 1):
                bbox = detection['bbox']
                print(f"  {i}. {detection['class_name']}: {detection['confidence']:.3f}")
                print(f"     BBox: ({bbox[0]}, {bbox[1]}) -> ({bbox[2]}, {bbox[3]})")
        else:
            print("No damage detected with current confidence threshold.")

        if args.save and 'saved_image' in results:
            print(f"\nAnnotated image saved to: {results['saved_image']}")

        # Custom output path
        if args.output:
            import cv2
            image = cv2.imread(args.image)
            yolo_results = detector.model(image, conf=args.confidence, verbose=False)
            annotated = detector._draw_detections(image, yolo_results[0])
            cv2.imwrite(args.output, annotated)
            print(f"Custom output saved to: {args.output}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()