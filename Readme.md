# AI-IAD: Industrial Safety Detection System

A comprehensive industrial safety monitoring system using deep learning and computer vision to detect various workplace hazards and unsafe behaviors.

## System Requirements

- **Operating System**: macOS (Apple Silicon support)
- **Python Version**: 3.12.9
- **Memory**: Minimum 8GB RAM (16GB+ recommended)
- **GPU**: Optional (CUDA support or Metal Performance Shaders for macOS)

## Installation

### 1. Clone/Setup the Project
```bash
cd /path/to/ai-iad
```

### 2. Create Virtual Environment
```bash
python -m venv env
```

### 3. Activate Virtual Environment
```bash
source ./env/bin/activate
```

### 4. Verify Python Version
```bash
python --version
# Output should be: Python 3.12.9
```

### 5. Upgrade pip
```bash
pip install --upgrade pip
```

### 6. Install Requirements
```bash
pip install -r requirements.txt
```

This will install all required packages:
- **OpenCV** (4.13.0.92) - Computer vision library
- **TensorFlow** (2.20.0) - Deep learning framework
- **PyTorch** (2.3.0) - Machine learning framework
- **Ultralytics** (8.2.13) - YOLOv8 object detection
- **NumPy** (>=1.24.0) - Numerical computing
- **Pillow** (10.2.0) - Image processing
- **scikit-learn** (1.4.2) - Machine learning utilities
- **matplotlib** (3.8.4) - Data visualization

## Project Structure

```
ai-iad/
├── Dataset/                          # Training and testing datasets
│   ├── behaviour_frames/             # Behavior classification data
│   ├── fire_smoke/                   # Fire and smoke detection data
│   └── Safe and Unsafe Behaviours/   # Behavior dataset (video files)
├── com/                              # Model files and additional resources
├── weights/                          # Pre-trained model weights
├── requirements.txt                  # Python dependencies
├── fire_detection_train.py           # Fire detection model training
├── fire_detection_demo.py            # Fire detection demo
├── fire_smoke_yolo.py                # YOLOv8-based fire/smoke detection
├── collision_detection.py            # Collision detection system
├── ppe_detection.py                  # PPE (helmet) detection
├── fall_detection.py                 # Worker fall detection
├── motionless_detection.py           # Motionless worker detection
├── extract_frames.py                 # Extract frames from videos
├── extract_frames_from_behaviors.py  # Extract frames from behavior videos ⭐
├── train_behavior.py                 # Behavior classification training
└── transfer_learning_behavior.py     # Advanced Transfer Learning (ResNet50) ⭐
```

## Pre-trained Models

The project includes the following pre-trained models:

- `best.pt` - Fine-tuned YOLOv8 model for industrial safety
- `yolov8n.pt` - YOLOv8 nano model (detection)
- `yolov8n-pose.pt` - YOLOv8 nano pose estimation model
- `fire_smoke_model.h5` - Fire and smoke classification model

## How to Run Programs

### 1. Fire Detection Training
Train a fire/smoke detection model using ResNet50:
```bash
python fire_detection_train.py
```
**Requirements**: Training dataset in `Dataset/fire_smoke/img_data/`
**Output**: Trained model saved as `fire_smoke_model.h5` and label dictionary

### 2. Fire Detection Demo
Run real-time fire and smoke detection via webcam using the trained model:
```bash
python fire_detection_demo.py
```
**Requirements**: `fire_smoke_model.h5` model file
**Features**: Brightness analysis, motion tracking, temporal smoothing

### 3. Fire/Smoke YOLO Detection
YOLOv8-based real-time fire and smoke detection system:
```bash
python fire_smoke_yolo.py
```
**Features**: 
- Real-time detection from webcam
- Confidence thresholding
- Motion-based filtering
- Audio/Visual alerts for fire/smoke detection
- Press 'Q' to exit

### 4. PPE (Helmet) Detection
Detect if workers are wearing safety helmets:
```bash
python ppe_detection.py
```
**Features**:
- Real-time helmet detection
- Color-coded status display (Green=Safe, Red=Unsafe)
- Risk level indication on video feed

### 5. Collision Detection
Advanced collision detection system using IoU and distance metrics:
```bash
python collision_detection.py
```
**Features**:
- Multi-object tracking
- IoU-based collision detection
- Distance and speed thresholds
- Real-time bounding box visualization

### 6. Fall Detection
Real-time worker fall detection using pose estimation:
```bash
python fall_detection.py
```
**Requirements**: `yolov8n-pose.pt` model
**Features**:
- Pose keypoint analysis
- Fall detection based on shoulder-hip position
- Person skeleton visualization on video feed

### 7. Motionless Detection
Detect workers who are motionless for an extended period:
```bash
python motionless_detection.py
```
**Requirements**: `yolov8n-pose.pt` model
**Features**:
- Movement history tracking
- Lying position detection
- Temporal threshold-based alerts
- Keypoint-based motion analysis

### 8. Extract Frames
Convert video dataset to frame images for training:
```bash
python extract_frames.py
```
**Configuration**: Update paths in script before running
```python
input_path = "Dataset/Safe and Unsafe Behaviours Dataset/test"
output_path = "Dataset/behaviour_frames/test"
```
**Features**: Extracts frames at specified intervals (default: every 20 frames)

### 9. Behavior Classification Training
Train a PyTorch ResNet18 model for unsafe behavior classification:
```bash
python train_behavior.py
```
**Requirements**: Behavior frame dataset in `Dataset/behaviour_frames/`
**Classes** (8 types):
- Safe walkway violation
- Unauthorized intervention
- Opened panel cover
- Carrying overload with forklift
- Safe walkway
- Authorized intervention
- Closed panel cover
- Safe carrying

**Features**:
- GPU acceleration (CUDA if available)
- Training and validation loops
- Epoch-based model training

### 10. Advanced Transfer Learning Training ⭐
**RECOMMENDED**: Train a powerful ResNet50 model using Transfer Learning on the complete Safe & Unsafe Behaviours Dataset:

**IMPORTANT: Two-Step Process**

**Step 1: Extract Frames from Videos** (Run FIRST!)
```bash
python extract_frames_from_behaviors.py
```
**Purpose**: Converts MP4 videos into JPEG frame images (required for training)
**Output**: Creates `.jpg` files in each class directory

**Step 2: Train Transfer Learning Model**
```bash
python transfer_learning_behavior.py
```
**Dataset**: `Dataset/Safe and Unsafe Behaviours Dataset/` (train/val/test)

**Advanced Features**:
- ✅ **ResNet50** backbone (stronger than ResNet18)
- ✅ **Transfer Learning** - Leverages ImageNet pre-training
- ✅ **Frozen Early Layers** - Preserves learned features, speeds up training
- ✅ **Data Augmentation** - Rotation, flipping, brightness, blur variations
- ✅ **Fine-tuned Layers** - Only last 2 layers trained for better generalization
- ✅ **Learning Rate Scheduling** - Adaptive learning rate based on validation
- ✅ **Early Stopping** - Prevents overfitting (patience: 10 epochs)
- ✅ **Per-Class Accuracy** - Detailed performance per behavior class
- ✅ **Gradient Clipping** - Stabilizes training
- ✅ **Best Model Checkpoint** - Saves model with best validation loss

**How Transfer Learning Works**:
```
ResNet50 (trained on 1.2M ImageNet images)
           ↓
    [Early layers FROZEN] ← General features (edges, shapes, patterns)
    [Last layers TRAINABLE] ← Fine-tune for your 8 behavior classes
           ↓
    Result: Better accuracy + Faster training + Less overfitting
```

**Configuration**:
```python
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = GPU (if available) or CPU
```

**Output**:
- `transfer_learning_behavior_model.pth` - Best trained model
- Per-class accuracy metrics
- Training time and statistics

**Expected Results**:
- Accuracy typically **85-95%** on validation set
- Much better generalization than basic ResNet18
- Individual behavior detection for each class

## Configuration & Customization

### Webcam Configuration
Most detection scripts use `cv2.VideoCapture(0)`:
- Change `0` to another number if using a different camera input

### Model Paths
Update model paths in scripts if using custom models:
```python
model = YOLO(r'path/to/model.pt')
```

### Detection Thresholds
Adjust confidence thresholds in detection scripts:
```python
FIRE_CONF = 0.75      # Fire detection confidence
SMOKE_CONF = 0.65     # Smoke detection confidence
IOU_THRESHOLD = 0.3   # Collision detection threshold
```

## Deactivate Virtual Environment
When done, deactivate the environment:
```bash
deactivate
```

## Troubleshooting

### Import Errors
Ensure all packages are installed:
```bash
pip install -r requirements.txt
```

### Model Not Found
Verify model files exist in the correct directories and paths in scripts match actual file locations.

### GPU/CUDA Issues
The system automatically falls back to CPU if CUDA is unavailable:
```python
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU mode
```

### Webcam Access
Ensure the application has webcam permissions on macOS:
- System Preferences → Security & Privacy → Camera

## Performance Notes

- **Real-time detection** requires adequate GPU memory or CPU processing power
- **First run** may take longer due to model initialization
- **Pose estimation** is computationally intensive; performance depends on hardware

## License & Project Information

This is an industrial safety detection system developed for autonomous workplace monitoring and hazard detection.

## Dependencies Version Summary

| Package | Version |
|---------|---------|
| Python | 3.12.9 |
| opencv-python | 4.13.0.92 |
| tensorflow | 2.20.0 |
| keras | >=3.10.0 |
| torch | 2.3.0 |
| torchvision | 0.18.0 |
| torchaudio | 2.3.0 |
| ultralytics | 8.2.13 |
| numpy | >=1.24.0 |
| pillow | 10.2.0 |
| scikit-learn | 1.4.2 |
| matplotlib | 3.8.4 |

---

**Last Updated**: April 2026
