import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import cv2


def load_coco_annotations(ann_file: str) -> Dict:
    with open(ann_file, 'r') as f:
        return json.load(f)


def filter_vehicle_classes(annotations: Dict, vehicle_classes: List[int]) -> Dict:
    categories = [cat for cat in annotations['categories'] if cat['id'] in vehicle_classes]
    anns = [ann for ann in annotations['annotations'] if ann['category_id'] in vehicle_classes]
    img_ids = set(ann['image_id'] for ann in anns)
    images = [img for img in annotations['images'] if img['id'] in img_ids]
    
    return {
        'info': annotations.get('info', {}),
        'licenses': annotations.get('licenses', []),
        'categories': categories,
        'images': images,
        'annotations': anns
    }


def create_train_val_split(
    annotations: Dict,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[Dict, Dict]:
    random.seed(seed)
    images = annotations['images'].copy()
    random.shuffle(images)
    
    split_idx = int(len(images) * (1 - val_ratio))
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    def get_split_data(images_subset):
        img_ids = set(img['id'] for img in images_subset)
        anns = [ann for ann in annotations['annotations'] if ann['image_id'] in img_ids]
        return {
            'info': annotations.get('info', {}),
            'licenses': annotations.get('licenses', []),
            'categories': annotations['categories'],
            'images': images_subset,
            'annotations': anns
        }
    
    return get_split_data(train_images), get_split_data(val_images)


def save_split(annotations: Dict, path: str):
    with open(path, 'w') as f:
        json.dump(annotations, f, indent=2)


def visualize_bbox(
    image_path: str,
    bboxes: List[List[float]],
    labels: List[int],
    class_names: List[str],
    output_path: str = None
):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255)
    ]
    
    for bbox, label in zip(bboxes, labels):
        x1, y1, x2, y2 = map(int, bbox)
        color = colors[label % len(colors)]
        
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label_text = class_names[label] if label < len(class_names) else str(label)
        cv2.putText(image, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    if output_path:
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    return image


def get_vehicle_classes_coco():
    return {
        'Car': 3,
        'Motorcycle': 4,
        'Bus': 6,
        'Truck': 8,
        'Bicycle': 2
    }