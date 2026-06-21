from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile
import cv2
import numpy as np

app = FastAPI()
model = YOLO('yolov8n.pt')

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    results = model(img)
    return {"detections": len(results[0].boxes) if results[0].boxes else 0}