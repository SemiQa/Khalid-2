from roboflow import Roboflow
from ultralytics import YOLO
import os


from roboflow import Roboflow

API_KEY = os.getenv("ROBOFLOW_API_KEY")
PROJECT_WORKSPACE = os.getenv("ROBOFLOW_PROJECT_WORKSPACE")
PROJECT_NAME = os.getenv("ROBOFLOW_PROJECT_NAME")

rf = Roboflow(api_key=API_KEY)
project = rf.workspace(PROJECT_WORKSPACE).project(PROJECT_NAME)
version = project.version(1)
dataset = version.download("yolov11")
                
# Path to the dataset's data.yaml file
data_yaml_path = os.path.join(dataset.location, "data.yaml")

# Load YOLOv11s model
model = YOLO('yolo11s.pt')

# Train the model
model.train(
    data=data_yaml_path,
    epochs=200,
    imgsz=640,
    project="runs/detect",
    name="train_yolov11s",
    device='cuda',  # Use GPU 0, change if necessary
)

print(f"Training complete. The best model is saved in the 'runs/detect/train_yolov11s/weights' directory.")
