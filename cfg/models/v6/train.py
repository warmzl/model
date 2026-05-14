from ultralytics import YOLO

import os
model = YOLO('yolov6.yaml')
model = YOLO('yolox_s.pth')
#model = YOLO('yolov8s.yaml').load('yolov8s.pt')  # build from YAML and transfer weights

# Train the model
results=model.train(data='111.yaml', epochs=400, imgsz=640)
results=model.val()

