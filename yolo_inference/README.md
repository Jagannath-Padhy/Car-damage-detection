# CarDD YOLO Inference System

A complete inference system for car damage detection using trained YOLOv11 models. This system can detect 6 types of car damage with high precision (default confidence: 0.90).

## 🚗 Detected Damage Types

- **Dent** - Physical indentations in car body
- **Scratch** - Surface scratches on paint/body
- **Crack** - Cracks in windshield, body panels
- **Glass Shatter** - Broken glass (windows, lights)
- **Lamp Broken** - Damaged headlights/taillights
- **Tire Flat** - Flat or damaged tires

## 🚀 Quick Start

### Installation

```bash
# Clone/navigate to the yolo_inference directory
cd yolo_inference

# Install dependencies
pip install -r requirements.txt

# Verify installation
python yolo_detector.py
```

### Basic Usage

```python
from yolo_detector import CarDamageDetector

# Initialize detector
detector = CarDamageDetector("models/trained.pt", confidence=0.90)

# Detect damage in single image
results = detector.detect_image("car_image.jpg", save_results=True)

# Print results
for detection in results['detections']:
    print(f"Found {detection['class_name']} with {detection['confidence']:.2f} confidence")
```

## 📁 Project Structure

```
yolo_inference/
├── models/
│   └── trained.pt              # Your trained YOLOv11 model
├── yolo_detector.py            # Main detection class
├── inference_demo.py           # Single image detection
├── batch_inference.py          # Batch processing
├── camera_detection.py         # Real-time camera detection
├── web_demo.py                 # Streamlit web interface
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── results/                    # Output directory
│   ├── images/                 # Annotated images
│   ├── camera/                 # Camera captures
│   └── logs/                   # Detection logs
└── test_images/                # Sample test images
```

## 🛠️ Usage Examples

### 1. Single Image Detection

Process a single image and view results:

```bash
# Basic detection
python inference_demo.py car_image.jpg --save --show

# Custom confidence threshold
python inference_demo.py car_image.jpg --confidence 0.8 --save

# Custom output path
python inference_demo.py car_image.jpg --output my_result.jpg
```

**Arguments:**
- `image`: Path to input image (required)
- `--model`: Path to model file (default: models/trained.pt)
- `--confidence`: Confidence threshold 0-1 (default: 0.90)
- `--save`: Save annotated image
- `--show`: Display image
- `--output`: Custom output path

### 2. Batch Processing

Process multiple images in a directory:

```bash
# Process all images in directory
python batch_inference.py /path/to/images --output-dir results/batch

# Summary only (no saved images)
python batch_inference.py /path/to/images --summary-only

# Custom file extensions
python batch_inference.py /path/to/images --extensions .jpg .png .bmp

# Save detailed JSON report
python batch_inference.py /path/to/images --json-report detailed_report.json
```

**Arguments:**
- `input_dir`: Directory with images (required)
- `--model`: Model path (default: models/trained.pt)
- `--confidence`: Confidence threshold (default: 0.90)
- `--output-dir`: Output directory (default: results/batch)
- `--extensions`: Image file extensions (default: .jpg .jpeg .png .bmp)
- `--summary-only`: Only show statistics
- `--json-report`: Save JSON report to file

### 3. Real-time Camera Detection

Live detection from webcam or camera:

```bash
# Default camera
python camera_detection.py

# Specific camera with custom settings
python camera_detection.py --camera 1 --confidence 0.8 --width 1280 --height 720

# Save detection frames
python camera_detection.py --save-frames

# Headless mode (no display)
python camera_detection.py --no-display
```

**Arguments:**
- `--model`: Model path (default: models/trained.pt)
- `--confidence`: Confidence threshold (default: 0.90)
- `--camera`: Camera device ID (default: 0)
- `--width/--height`: Frame dimensions (default: 640x480)
- `--fps`: Camera FPS (default: 30)
- `--save-frames`: Save frames with detections
- `--fullscreen`: Display in fullscreen
- `--no-display`: Headless mode

**Camera Controls:**
- `Q` - Quit
- `S` - Save current frame
- `SPACE` - Pause/Resume
- `+/-` - Adjust confidence threshold
- `F` - Toggle fullscreen

### 4. Web Interface

Launch interactive web interface:

```bash
# Start web app
streamlit run web_demo.py

# Custom port
streamlit run web_demo.py --server.port 8501
```

Then open http://localhost:8501 in your browser.

**Features:**
- Drag & drop image upload
- Real-time confidence adjustment
- Interactive results display
- Download annotated images
- Export JSON results
- Damage statistics visualization

## 🔧 API Reference

### CarDamageDetector Class

```python
detector = CarDamageDetector(
    model_path="models/trained.pt",    # Path to trained model
    confidence=0.90,                   # Detection confidence threshold
    device=None                        # Device: 'cuda', 'cpu', 'mps', or None for auto
)
```

**Methods:**

#### `detect_image(image_path, save_results=True, show_image=False)`
Detect damage in a single image.

**Returns:**
```python
{
    "image_name": "car.jpg",
    "image_shape": [480, 640, 3],
    "detection_count": 2,
    "detections": [
        {
            "class_id": 0,
            "class_name": "dent",
            "confidence": 0.95,
            "bbox": [120, 150, 200, 220],
            "bbox_normalized": [0.1875, 0.3125, 0.3125, 0.458]
        }
    ],
    "timestamp": "2024-04-08T21:30:00",
    "saved_image": "results/images/detected_car.jpg"
}
```

#### `detect_batch(input_dir, output_dir="results/batch", image_extensions=['.jpg', '.jpeg', '.png', '.bmp'])`
Process multiple images.

#### `detect_camera(camera_id=0, save_detections=False)`
Real-time camera detection.

#### `get_model_info()`
Get model information.

#### `set_confidence(confidence)`
Update confidence threshold.

## 🎯 Performance Guidelines

### Confidence Threshold Recommendations

- **0.95+** - Very high precision, may miss some damages
- **0.90** - High precision (recommended for production)
- **0.80** - Balanced precision/recall
- **0.70** - Higher recall, more false positives
- **0.50** - Maximum recall, many false positives

### Device Performance

- **CUDA GPU**: ~50-100 FPS depending on GPU
- **Apple MPS**: ~30-50 FPS on M1/M2 chips
- **CPU**: ~5-15 FPS depending on processor

### Image Requirements

- **Supported formats**: JPG, PNG, BMP
- **Recommended size**: 640x640 or larger
- **Quality**: Clear, well-lit images work best
- **Distance**: Car should fill most of the frame

## 🔍 Troubleshooting

### Common Issues

**1. Model not found**
```
FileNotFoundError: Model file not found: models/trained.pt
```
- Ensure `trained.pt` is in the `models/` directory
- Check file permissions

**2. No GPU acceleration**
```
Using CPU (CUDA not available)
```
- Install PyTorch with CUDA support
- Verify NVIDIA drivers and CUDA installation

**3. Camera not opening**
```
Error: Could not open camera 0
```
- Try different camera IDs (0, 1, 2...)
- Check camera permissions
- Close other applications using camera

**4. Low detection performance**
```
No damage detected
```
- Lower confidence threshold (--confidence 0.7)
- Ensure good image quality and lighting
- Verify car is clearly visible in frame

### Performance Optimization

**For faster inference:**
- Use GPU acceleration (CUDA/MPS)
- Reduce image resolution
- Increase confidence threshold
- Use smaller model variant

**For better accuracy:**
- Use higher resolution images
- Ensure good lighting conditions
- Use lower confidence threshold
- Consider multiple angles

## 📊 Output Formats

### Image Annotations
- Colored bounding boxes around damage
- Damage type labels
- Confidence scores
- Auto-saved to `results/images/`

### JSON Results
```json
{
  "image_name": "car.jpg",
  "detection_count": 2,
  "detections": [
    {
      "class_name": "dent",
      "confidence": 0.95,
      "bbox": [120, 150, 200, 220]
    }
  ],
  "timestamp": "2024-04-08T21:30:00"
}
```

### Batch Reports
- Processing statistics
- Damage distribution
- Per-image results
- Performance metrics
- Auto-saved to `results/batch/batch_results.json`

## 🚀 Integration Examples

### Use in Other Applications

```python
# Import detector
from yolo_inference.yolo_detector import CarDamageDetector

# Initialize once
detector = CarDamageDetector()

# Process images from your application
results = detector.detect_image(user_uploaded_image)

# Handle results
if results['detection_count'] > 0:
    print(f"Found {results['detection_count']} damages")
    for damage in results['detections']:
        print(f"- {damage['class_name']}: {damage['confidence']:.2f}")
```

### REST API Integration

```python
# Flask example
from flask import Flask, request, jsonify
from yolo_detector import CarDamageDetector

app = Flask(__name__)
detector = CarDamageDetector()

@app.route('/detect', methods=['POST'])
def detect_damage():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'})

    image_file = request.files['image']
    results = detector.detect_image(image_file)
    return jsonify(results)
```

## 📝 License

This project uses the trained YOLOv11 model for car damage detection. Please refer to the original project license for usage terms.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📞 Support

For issues and questions:
1. Check this README for common solutions
2. Review error messages and logs
3. Test with sample images
4. Check system requirements

---

**CarDD YOLO Inference System** - Reliable car damage detection with YOLOv11