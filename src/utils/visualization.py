import cv2
import numpy as np
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont


CLASS_COLORS = {
    'Car': (0, 255, 0),
    'Bus': (255, 0, 0),
    'Truck': (0, 0, 255),
    'Motorcycle': (255, 255, 0),
    'Bicycle': (255, 0, 255)
}


def draw_boxes(
    image: np.ndarray,
    detections: List[Dict],
    show_labels: bool = True,
    show_confidence: bool = True
) -> np.ndarray:
    img_copy = image.copy()
    
    for det in detections:
        bbox = det['bbox']
        confidence = det['confidence']
        class_name = det['class_name']
        
        color = CLASS_COLORS.get(class_name, (255, 255, 255))
        
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
        
        if show_labels:
            label = class_name
            if show_confidence:
                label += f" {confidence:.2f}"
            
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                img_copy,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 10, y1),
                color,
                -1
            )
            
            cv2.putText(
                img_copy,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
    
    return img_copy


def visualize_predictions(
    image: np.ndarray,
    predictions: List[Dict],
    save_path: str = None
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))
    
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax1.set_title("Original Image")
    ax1.axis('off')
    
    annotated = draw_boxes(image, predictions)
    ax2.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    ax2.set_title(f"Detected Objects: {len(predictions)}")
    ax2.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_confusion_matrix(
    predictions: List[Dict],
    targets: List[Dict],
    class_names: List[str]
) -> np.ndarray:
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for img_preds, img_targets in zip(predictions, targets):
        for pred in img_preds:
            best_iou = 0
            best_target = None
            
            for target in img_targets:
                iou = compute_iou(pred['bbox'], target['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_target = target
            
            if best_iou >= 0.5 and best_target:
                cm[pred['label']][best_target['label']] += 1
            else:
                cm[pred['label']][-1] += 1
    
    return cm


def compute_iou(box1: List[float], box2: List[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


def create_annotation_overlay(
    image: np.ndarray,
    predictions: List[Dict],
    output_path: str
) -> None:
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    overlay = Image.new('RGBA', pil_image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for det in predictions:
        bbox = det['bbox']
        color = CLASS_COLORS.get(det['class_name'], (255, 255, 255))
        
        draw.rectangle(
            [bbox[0], bbox[1], bbox[2], bbox[3]],
            outline=color,
            width=3
        )
        
        label = f"{det['class_name']} {det['confidence']:.2f}"
        draw.text(
            (bbox[0], bbox[1] - 25),
            label,
            fill=color,
            font=font
        )
    
    result = Image.alpha_composite(
        pil_image.convert('RGBA'),
        overlay
    )
    
    result.convert('RGB').save(output_path)