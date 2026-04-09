#!/usr/bin/env python3
"""
Real-time Camera Detection for CarDD Damage Detection
Live damage detection from webcam or camera feed
"""

import argparse
import sys
import cv2
from pathlib import Path
from yolo_detector import CarDamageDetector

def main():
    parser = argparse.ArgumentParser(description="CarDD Real-time Camera Damage Detection")
    parser.add_argument("--model", default="models/trained.pt", help="Path to trained model")
    parser.add_argument("--confidence", type=float, default=0.90, help="Confidence threshold")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID")
    parser.add_argument("--width", type=int, default=640, help="Camera frame width")
    parser.add_argument("--height", type=int, default=480, help="Camera frame height")
    parser.add_argument("--fps", type=int, default=30, help="Camera FPS")
    parser.add_argument("--save-frames", action="store_true", help="Save frames with detections")
    parser.add_argument("--fullscreen", action="store_true", help="Display in fullscreen mode")
    parser.add_argument("--no-display", action="store_true", help="Run without display (headless)")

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
        print(f"Model: {Path(info['model_path']).name} ({info['model_size']})")
        print(f"Device: {info['device']}")
        print(f"Confidence: {info['confidence_threshold']}")
        print(f"Classes: {list(info['classes'].values())}")

        # Test camera
        print(f"\nTesting camera {args.camera}...")
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"Error: Could not open camera {args.camera}")
            print("Available cameras:")
            for i in range(5):  # Test first 5 camera indices
                test_cap = cv2.VideoCapture(i)
                if test_cap.isOpened():
                    print(f"  Camera {i}: Available")
                    test_cap.release()
                else:
                    print(f"  Camera {i}: Not available")
            sys.exit(1)

        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(cap.get(cv2.CAP_PROP_FPS))

        print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps}fps")

        if args.no_display:
            print("Running in headless mode (no display)")
        else:
            print("\nStarting real-time detection...")
            print("Controls:")
            print("  'q' - Quit")
            print("  's' - Save current frame")
            print("  '+' - Increase confidence")
            print("  '-' - Decrease confidence")
            print("  'f' - Toggle fullscreen")
            print("  'SPACE' - Pause/Resume")

        # Initialize variables
        frame_count = 0
        paused = False
        detection_count = 0
        total_detections = 0

        # Create results directory if saving frames
        if args.save_frames:
            results_dir = Path("results/camera")
            results_dir.mkdir(parents=True, exist_ok=True)

        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Failed to read from camera")
                        break

                    # Run detection
                    results = detector.model(frame, conf=args.confidence, verbose=False)

                    # Count detections in this frame
                    frame_detections = 0
                    if results[0].boxes is not None:
                        frame_detections = len(results[0].boxes.conf[results[0].boxes.conf >= args.confidence])

                    if frame_detections > 0:
                        detection_count += 1
                        total_detections += frame_detections

                    # Draw detections
                    annotated_frame = detector._draw_detections(frame.copy(), results[0])

                    # Add info overlay
                    add_camera_info_overlay(annotated_frame, frame_count, args.confidence,
                                          frame_detections, detection_count, total_detections)

                    # Save frame if detections found and saving enabled
                    if args.save_frames and frame_detections > 0:
                        save_path = results_dir / f"detection_{frame_count:06d}.jpg"
                        cv2.imwrite(str(save_path), annotated_frame)

                    frame_count += 1

                    if not args.no_display:
                        # Display frame
                        window_name = 'CarDD Real-time Damage Detection'
                        cv2.imshow(window_name, annotated_frame)

                        # Handle fullscreen
                        if args.fullscreen:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

                if not args.no_display:
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        save_path = Path("results/camera") / f"manual_save_{frame_count:06d}.jpg"
                        save_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(save_path), annotated_frame)
                        print(f"Frame saved to {save_path}")
                    elif key == ord(' '):
                        paused = not paused
                        print("Paused" if paused else "Resumed")
                    elif key == ord('+') or key == ord('='):
                        args.confidence = min(1.0, args.confidence + 0.05)
                        detector.set_confidence(args.confidence)
                        print(f"Confidence: {args.confidence:.2f}")
                    elif key == ord('-'):
                        args.confidence = max(0.1, args.confidence - 0.05)
                        detector.set_confidence(args.confidence)
                        print(f"Confidence: {args.confidence:.2f}")
                    elif key == ord('f'):
                        # Toggle fullscreen
                        args.fullscreen = not args.fullscreen
                        if args.fullscreen:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        else:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                else:
                    # Headless mode - run for a limited time or until interrupted
                    if frame_count % 100 == 0:
                        print(f"Processed {frame_count} frames, {detection_count} frames with detections")

        except KeyboardInterrupt:
            print("\nDetection interrupted by user")

        finally:
            cap.release()
            if not args.no_display:
                cv2.destroyAllWindows()

            # Print final statistics
            print(f"\n=== Detection Statistics ===")
            print(f"Total frames processed: {frame_count}")
            print(f"Frames with detections: {detection_count}")
            print(f"Total damage instances: {total_detections}")
            if frame_count > 0:
                print(f"Detection rate: {detection_count/frame_count*100:.1f}%")
            if args.save_frames:
                print(f"Saved frames: {results_dir}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def add_camera_info_overlay(image, frame_count, confidence, frame_detections,
                          total_detection_frames, total_detections):
    """Add information overlay to camera feed"""
    height, width = image.shape[:2]

    # Background for text
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (300, 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)

    # Text information
    info_text = [
        f"Frame: {frame_count}",
        f"Confidence: {confidence:.2f}",
        f"Current: {frame_detections} detections",
        f"Total: {total_detections} detections",
        f"Detection frames: {total_detection_frames}"
    ]

    for i, text in enumerate(info_text):
        y_pos = 20 + i * 20
        cv2.putText(image, text, (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Instructions at bottom
    instructions = "Q:Quit | S:Save | Space:Pause | +/-:Confidence | F:Fullscreen"
    cv2.putText(image, instructions, (10, height - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


if __name__ == "__main__":
    main()