from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import uvicorn
import cv2
import numpy as np
import base64
import json
import time
import sqlite3
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
import torch
import torchvision

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except:
    YOLO_AVAILABLE = False

try:
    from transformers import DetrForObjectDetection, DetrImageProcessor
    DETR_AVAILABLE = True
except:
    DETR_AVAILABLE = False

app = FastAPI(title="Vehicle Detection API")

BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / "detection_history.db"
CLASSES = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
device = 'cuda' if torch.cuda.is_available() else 'cpu'

models = {}
loaded = {}

@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            filename TEXT,
            model_name TEXT,
            num_objects INTEGER,
            processing_time REAL,
            result_json TEXT
        )''')
        conn.commit()

init_db()

if YOLO_AVAILABLE:
    try:
        models['yolo'] = YOLO('yolo11n.pt')
        loaded['yolo'] = True
        print("YOLO loaded")
    except Exception as e:
        loaded['yolo'] = False
        print(f"YOLO failed: {e}")
else:
    loaded['yolo'] = False

if DETR_AVAILABLE:
    try:
        models['detr'] = DetrForObjectDetection.from_pretrained('facebook/detr-resnet-50')
        models['detr_processor'] = DetrImageProcessor.from_pretrained('facebook/detr-resnet-50')
        models['detr'].to(device)
        models['detr'].eval()
        loaded['detr'] = True
        print("DETR loaded")
    except Exception as e:
        loaded['detr'] = False
        print(f"DETR failed: {e}")
else:
    loaded['detr'] = False

try:
    models['faster_rcnn'] = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    )
    models['faster_rcnn'].to(device)
    models['faster_rcnn'].eval()
    loaded['faster_rcnn'] = True
    print("Faster R-CNN loaded")
except Exception as e:
    loaded['faster_rcnn'] = False
    print(f"Faster R-CNN failed: {e}")

try:
    models['retinanet'] = torchvision.models.detection.retinanet_resnet50_fpn(
        weights=torchvision.models.detection.RetinaNet_ResNet50_FPN_Weights.COCO_V1
    )
    models['retinanet'].to(device)
    models['retinanet'].eval()
    loaded['retinanet'] = True
    print("RetinaNet loaded")
except Exception as e:
    loaded['retinanet'] = False
    print(f"RetinaNet failed: {e}")

print(f"\nLoaded models: {[k for k,v in loaded.items() if v]}")

COCO_VEHICLES = [1, 2, 3, 5, 7]
LABEL_MAP = {1: 4, 2: 0, 3: 3, 5: 1, 7: 2}

def predict_yolo(img, thresh=0.25):
    results = models['yolo'](img, conf=thresh, verbose=False)
    dets = []
    if results and results[0].boxes:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        labels = results[0].boxes.cls.cpu().numpy().astype(int)
        for b, s, l in zip(boxes, scores, labels):
            name = CLASSES[l] if l < len(CLASSES) else f"Class_{l}"
            dets.append({'bbox': b.tolist(), 'confidence': float(s), 'class_id': int(l), 'class_name': name})
    return dets

def predict_detr(img, thresh=0.7):
    if not loaded.get('detr'):
        return []
    try:
        inputs = models['detr_processor'](images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = models['detr'](**inputs)
        target = torch.tensor([[img.shape[0], img.shape[1]]])
        results = models['detr_processor'].post_process_object_detection(out, target_sizes=target, threshold=thresh)[0]
        dets = []
        for b, s, l in zip(results['boxes'].cpu().numpy(), results['scores'].cpu().numpy(), results['labels'].cpu().numpy()):
            if l in COCO_VEHICLES:
                name = LABEL_MAP.get(l, 'Unknown')
                if isinstance(name, int):
                    name = CLASSES[name]
                dets.append({'bbox': b.tolist(), 'confidence': float(s), 'class_id': int(l), 'class_name': name})
        return dets
    except:
        return []

def predict_torchvision(img, model_key, thresh=0.5):
    if not loaded.get(model_key):
        return []
    try:
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = tensor.to(device)
        with torch.no_grad():
            out = models[model_key]([tensor])[0]
        mask = out['scores'] > thresh
        boxes = out['boxes'][mask].cpu().numpy()
        scores = out['scores'][mask].cpu().numpy()
        labels = out['labels'][mask].cpu().numpy()
        dets = []
        for b, s, l in zip(boxes, scores, labels):
            if l in COCO_VEHICLES:
                name = LABEL_MAP.get(l, 'Unknown')
                if isinstance(name, int):
                    name = CLASSES[name]
                dets.append({'bbox': b.tolist(), 'confidence': float(s), 'class_id': int(l), 'class_name': name})
        return dets
    except:
        return []

def draw_boxes(img, dets):
    img_copy = img.copy()
    colors = {'Car': (0,255,0), 'Bus': (255,0,0), 'Truck': (0,0,255), 'Motorcycle': (255,255,0), 'Bicycle': (255,0,255)}
    for d in dets:
        x1,y1,x2,y2 = map(int, d['bbox'])
        color = colors.get(d['class_name'], (255,255,255))
        cv2.rectangle(img_copy, (x1,y1), (x2,y2), color, 2)
        label = f"{d['class_name']} {d['confidence']:.2f}"
        cv2.putText(img_copy, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img_copy

@app.get("/")
def root():
    return {
        "service": "Vehicle Detection",
        "version": "2.0",
        "device": device,
        "loaded": [k for k,v in loaded.items() if v]
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "loaded": [k for k,v in loaded.items() if v]
    }

@app.get("/models")
def get_models():
    result = []
    for key in ['yolo', 'detr', 'faster_rcnn', 'retinanet']:
        names = {'yolo': 'YOLO11', 'detr': 'DETR', 'faster_rcnn': 'Faster R-CNN', 'retinanet': 'RetinaNet'}
        types = {'yolo': 'One-stage CNN', 'detr': 'Transformer', 'faster_rcnn': 'Two-stage CNN', 'retinanet': 'One-stage Focal Loss'}
        frameworks = {'yolo': 'Ultralytics', 'detr': 'HuggingFace', 'faster_rcnn': 'Torchvision', 'retinanet': 'Torchvision'}
        result.append({
            "id": key,
            "name": names.get(key, key),
            "type": types.get(key, 'Unknown'),
            "loaded": loaded.get(key, False),
            "framework": frameworks.get(key, 'Unknown'),
            "classes": CLASSES,
            "num_classes": len(CLASSES)
        })
    return {"models": result, "total": len(result)}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_type: str = Query("yolo"),
    conf_thresh: float = Query(0.25)
):
    start = time.time()
    try:
        if not loaded.get(model_type, False):
            return JSONResponse({"success": False, "error": f"Model {model_type} not loaded"}, 503)
        
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse({"success": False, "error": "Invalid image"}, 400)
        
        if model_type == 'yolo':
            dets = predict_yolo(img, conf_thresh)
        elif model_type == 'detr':
            dets = predict_detr(img, conf_thresh)
        elif model_type in ['faster_rcnn', 'retinanet']:
            dets = predict_torchvision(img, model_type, conf_thresh)
        else:
            dets = []
        
        proc_time = time.time() - start
        
        annotated = draw_boxes(img, dets)
        _, buf = cv2.imencode('.jpg', annotated)
        b64 = base64.b64encode(buf).decode('utf-8')
        
        with get_db() as conn:
            conn.execute('''INSERT INTO detections (filename, model_name, num_objects, processing_time, result_json)
                VALUES (?, ?, ?, ?, ?)''',
                (file.filename, model_type, len(dets), proc_time, json.dumps(dets)))
            conn.commit()
        
        return JSONResponse({
            "success": True,
            "num_objects": len(dets),
            "detections": dets,
            "processing_time": proc_time,
            "model_name": model_type,
            "annotated_image": b64
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, 500)

@app.get("/stats")
def stats():
    with get_db() as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        by_model = conn.execute("SELECT model_name, COUNT(*) as cnt FROM detections GROUP BY model_name").fetchall()
        return {"total_detections": total, "by_model": [dict(row) for row in by_model]}

@app.get("/history")
def history(limit: int = 50):
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM detections ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)