# Khalid-2

Khalid-2 is a local web application that performs real-time object detection on video streams. It is designed to act as a "smart eye," allowing you to track specific objects (like drones) using computer vision, directly from a web browser.

The system processes video from USB or CSI cameras and streams the annotated feed to a dashboard where you can toggle detection, switch models, and monitor system performance. While it runs on standard computers, it includes specific optimizations for NVIDIA Jetson devices for embedded use cases.

![Khalid-2 Dashboard](media/screenshot.png)

## Key Features

*   **Web-Based Control:** Manage the camera and view the live feed from any device on the network.
*   **Multi-Model Support:** Comes with pre-trained models for drones and common objects. You can swap models instantly through the interface.
*   **Hardware Flexibility:** Works with standard webcams and specialized embedded cameras (V4L2/CSI).
*   **Performance Optimization:** Includes tools to convert models to TensorRT for higher frame rates on NVIDIA hardware.
*   **Laser Tracking Integration:** Supports controlling a pan/tilt laser turret via Arduino to physically track detected objects.

## Installation

This project uses `uv` for dependency management.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/SemiQa/Khalid-2
    cd Khalid-2
    ```

2.  **Install dependencies:**
    ```bash
    # Install uv if needed
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Sync dependencies
    uv sync
    ```

3.  **Setup configuration:**
    ```bash
    cp .env.example .env
    ```
    You can edit `.env` to set your default preferences, but the defaults work for most local setups.

## Usage

To start the system:

```bash
uv run app.py
```

Once running, open your browser to `http://localhost:8080`.

From the dashboard, you can:
*   **Start/Stop** the camera feed.
*   **Select Model** to change what the system is looking for (e.g., `drone.pt` or `everyday_objects.pt`).
*   **Adjust Settings** like confidence thresholds and video quality.

## Hardware (Optional)

Khalid-2 works with standard USB webcams as well as V4L2/CSI cameras on embedded devices like NVIDIA Jetson. Ensure your camera is connected and recognized by the system.

We used reComputer J4011 - Nvidia Jetson Orin NX, Arduino for controlling the servos and Arducam as our camera.

1- Connect to the reComputer J4011 via SSH or terminal.
2- Make sure the camera is connected to the CSI port.
3- Install necessary drivers for the camera if required [Arducam documentation](https://docs.arducam.com/Nvidia-Jetson-Camera/Jetvariety-Camera/Quick-Start-Guide/#special-guide-for-arducam-new-ar0234)
4- Test the camera using `v4l2-ctl` or similar tools to ensure it's working.
5- Install and configure Khalid-2 as per the installation instructions above.
6- Run the application and see the live feed from the CSI camera in the web interface.
If everything works until now and you can see the camera feed with object detection, you are ready to connect the Arduino for laser tracking.
7- Connect the Arduino to the your computer via USB.
8- Install the Arduino IDE and upload the `laser_tracking.ino` sketch from the `arduino/` directory to your Arduino board.
9- Make the cable connections between the Arduino and the servos as per the comments in the `laser_tracking.ino` sketch.
10- Start the Khalid-2 application again and enable "Laser Tracking" from the web interface settings.

## Laser Tracking

Khalid-2 supports a pan/tilt laser turret (via Arduino/Serial) to physically track detected objects.

1.  **Hardware:** Arduino with two servos (X and Y axis) connected via USB.
2.  **Setup:** The system automatically detects the Arduino on `/dev/ttyACM*` or `/dev/ttyUSB*`.
3.  **Usage:** Enable "Laser Tracking" in the web interface settings.

## Hardware Acceleration

If you are running on an NVIDIA Jetson or a PC with a dedicated NVIDIA GPU, you can significantly improve performance by converting the models to TensorRT engines.

To convert the included drone model:
```bash
uv run scripts/convert_tensorrt.py --model weights/drone.pt --half
```
*Note: The `--half` flag enables FP16 precision, which is recommended for Jetson devices.*

Once converted, the new engine file will appear in the model selection list automatically.

## Custom Models

Khalid-2 supports standard YOLOv11 models (`.pt`). If you have a custom model trained on your own data:
1.  Place your `.pt` file in the `weights/` directory.
2.  Refresh the web interface.
3.  Select your model from the dropdown.

For training new models, you can use the included `scripts/train.py` as a starting point.