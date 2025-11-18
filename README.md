# Khalid-2 🎯

An intelligent camera tracking system that uses **YOLOv11-based custom models** for real-time object detection. Optimized for **NVIDIA Jetson** devices with **TensorRT** acceleration for maximum performance.

![Khalid-2 dashboard](media/screenshot.png)

## 🌟 Features

- **Real-time Object Detection** - Uses YOLOv11-based custom models for fast and accurate object detection
- **TensorRT Optimization** - Converts models to TensorRT engines for up to 3x faster inference on NVIDIA GPUs
- **Web Interface** - Clean Flask-based web UI for monitoring and control
- **Camera Auto-Detection** - Automatically detects and configures Arducam and V4L2 cameras
- **Multiple Model Support** - Switch between different trained models (drones, everyday objects, custom models)
- **Performance Monitoring** - Real-time FPS, inference time, and system resource monitoring

## 🔧 Hardware Requirements

### Essential Components:
- **Computer**: NVIDIA Jetson (Nano, Xavier, Orin) or any system with CUDA-capable GPU
- **Camera**: USB camera (Arducam recommended) or CSI camera for Jetson

### Optional:
- **Mount**: For stable camera positioning

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/SemiQa/Khalid-2
cd Khalid-2
```

### 2. Install Dependencies
This project uses **uv** as the package manager:

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv sync
```

### 3. Configure Environment
Copy the sample file and update any values you need (host, port, default model, Roboflow API keys, etc.):

```bash
cp .env.example .env
# then edit .env to match your hardware/network
```

### 4. Hardware Setup
1. **Connect Camera**: Plug in USB camera or configure CSI camera

## 🚀 Quick Start

### 1. Basic Setup
```bash
# Run the application with default settings
uv run app.py
```

### 2. Open Web Interface
Navigate to `http://localhost:8080` in your browser to access the control panel.

### 3. Start Detection
Click "Start" in the web interface to begin real-time object detection.

---

## ⚡ TensorRT Optimization Guide

TensorRT optimization can provide **2-3x performance improvement** on NVIDIA GPUs. Follow these steps:

### Step 1: Verify CUDA Installation
```bash
# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Step 2: Convert Your Model to TensorRT

#### For Drone Detection Model:
```bash
uv run scripts/convert_tensorrt.py --model weights/drone.pt --workspace 1 --half
```

#### For Everyday Objects Model:
```bash
uv run scripts/convert_tensorrt.py --model weights/everyday_objects.pt --workspace 2 --half
```

#### For Custom Models:
```bash
uv run scripts/convert_tensorrt.py --model your_model.pt --workspace 1 --half
```

### Step 3: Optimization Parameters

| Parameter | Description | Recommended Values |
|-----------|-------------|-------------------|
| `--workspace` | GPU memory allocation (GB) | 1-2 GB for most models |
| `--half` | Use FP16 precision | Always use for Jetson |
| `--no-half` | Disable FP16 | Only for debugging |
| `--imgsz` | Input image size | 640 (default) |
| `--benchmark` | Run performance comparison | Add for testing |

### Step 4: Benchmark Performance
```bash
uv run scripts/convert_tensorrt.py --model weights/drone.pt --workspace 1 --half --benchmark
```

This will show you the performance improvement:
```
📊 Original model: Average inference time: 45.20ms, FPS: 22.1
⚡ TensorRT engine: Average inference time: 15.80ms, FPS: 63.3
🎯 Performance improvement: 2.86x faster, 186.4% more FPS
```

### Step 5: Advanced TensorRT Options

#### For Maximum Performance (Higher Memory Usage):
```bash
uv run scripts/convert_tensorrt.py --model weights/drone.pt --workspace 4 --half --imgsz 640
```

#### For Lower Memory Devices:
```bash
uv run scripts/convert_tensorrt.py --model weights/drone.pt --workspace 1 --no-half --imgsz 480
```

#### Batch Processing Multiple Models:
```bash
# Convert all .pt models in the directory
for model in *.pt; do
    uv run scripts/convert_tensorrt.py --model "$model" --workspace 1 --half
done
```

---

## 🖥️ Running the Application

### Method 1: Simple Launch
```bash
# Run with default settings
uv run app.py
```

### Method 2: Custom Configuration
```bash
# Run with specific camera and settings
uv run app.py --source 0 --model weights/drone.pt --tensorrt --half --fps 30
```

### Method 3: Advanced Configuration
```bash
uv run app.py \
    --host 0.0.0.0 \
    --port 5000 \
    --model weights/everyday_objects.engine \
    --source 0 \
    --width 640 \
    --height 640 \
    --fps 30 \
    --conf 0.4 \
    --tensorrt \
    --half
```

### Available Command Line Options:

| Option | Description | Default |
|--------|-------------|---------|
| `--host` | Server host address | 0.0.0.0 |
| `--port` | Server port | 5000 |
| `--model` | Path to model file | Auto-detect |
| `--source` | Camera index or video file | 0 |
| `--width` | Frame width | 640 |
| `--height` | Frame height | 640 |
| `--fps` | Target FPS | 30 |
| `--conf` | Confidence threshold | 0.4 |
| `--tensorrt` | Enable TensorRT | False |
| `--half` | Use FP16 precision | True |

### Usage Examples:

#### High Performance Mode (Jetson):
```bash
uv run app.py --model weights/drone.engine --tensorrt --half --fps 60 --conf 0.5
```

#### Debug Mode (CPU):
```bash
uv run app.py --model weights/drone.pt --device cpu --fps 15
```

#### External Camera:
```bash
uv run app.py --source 1 --model weights/everyday_objects.engine
```

#### Video File Processing:
```bash
uv run app.py --source path/to/video.mp4 --model weights/drone.pt
```

---

## 🎮 Web Interface Guide

### Main Dashboard
- **Video Stream**: Live camera feed with detection overlays
- **Start/Stop**: Control detection system
- **Model Selection**: Switch between available models
- **Performance Metrics**: Real-time FPS and inference time

### Settings Panel
- **Detection Settings**: Confidence threshold, IoU threshold
- **Performance**: Frame skip, buffer size, adaptive quality
- **Camera**: Resolution, FPS, source selection

---

## 🤖 Training Custom Models

### Step 1: Prepare Your Dataset
```bash
# Install Roboflow for dataset management
uv add roboflow
```

### Step 2: Configure Training Script
Edit `scripts/train.py` with your Roboflow project details:
```python
# Your Roboflow API key and project
rf = Roboflow(api_key="your_api_key")
project = rf.workspace("your_workspace").project("your_project")
```

### Step 3: Start Training
```bash
# Train a new model
uv run scripts/train.py
```

### Step 4: Convert to TensorRT
```bash
# Convert your trained model
uv run scripts/convert_tensorrt.py --model runs/detect/train_yolov11s/weights/best.pt --workspace 2 --half
```

---

## 🔧 Troubleshooting

### Common Issues:

#### Camera Not Detected
```bash
# List available cameras
uv run app.py --list-cameras

# Try different camera indices
uv run app.py --source 1
# or
uv run app.py --source 2
```

#### CUDA Out of Memory
```bash
# Reduce workspace size
uv run scripts/convert_tensorrt.py --model weights/drone.pt --workspace 1

# Or reduce input resolution
uv run app.py --width 416 --height 416
```

#### Low Performance
```bash
# Enable TensorRT optimization
uv run scripts/convert_tensorrt.py --model your_model.pt --workspace 2 --half

# Increase frame skipping
uv run app.py --frame-skip 3

# Reduce max detections
uv run app.py --max-det 20
```

---

## 📊 Performance Optimization Tips

### For Maximum Speed:
1. **Use TensorRT**: Convert all models to `.engine` format
2. **Enable FP16**: Use `--half` flag for 2x speed boost on modern GPUs  
3. **Optimize Resolution**: Use 640x640 or 416x416 for best speed/accuracy balance
4. **Adjust Frame Skip**: Skip frames during high load periods
5. **Tune Confidence**: Higher confidence = fewer detections = faster processing

### For Maximum Accuracy:
1. **Use Full Precision**: Remove `--half` flag
2. **Higher Resolution**: Use 640x640 or higher
3. **Lower Confidence**: Detect more objects with lower threshold
4. **No Frame Skipping**: Process every frame
5. **Custom Training**: Train models on your specific use case

---

## 📁 Project Structure

```
Khalid-2/
├── app.py                 # Minimal entrypoint (uv run app.py)
├── khalid2/               # Application package
│   ├── __init__.py
│   ├── cli.py            # CLI + server bootstrap
│   ├── hardware/
│   │   └── cameras.py    # V4L2 helpers
│   ├── models/
│   │   └── registry.py   # Model discovery helpers
│   ├── server/
│   │   ├── __init__.py   # Flask factory
│   │   └── routes.py     # HTTP routes
│   ├── system/
│   │   ├── devices.py
│   │   └── stats.py
│   └── video/
│       └── processor.py  # Detection pipeline
├── scripts/
│   ├── convert_tensorrt.py
│   └── train.py
├── media/
│   └── screenshot.png
├── templates/
│   └── index.html
├── weights/
│   ├── drone.pt
│   ├── everyday_objects.pt
│   └── *.engine / custom weights
├── .env.example
├── pyproject.toml
└── README.md
```