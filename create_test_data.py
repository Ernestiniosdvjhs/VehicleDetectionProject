import os
import json
import cv2
import numpy as np
from pathlib import Path
import random

def create_test_images():
    print("Creating test images...")
    
    Path('data/images/train2017').mkdir(parents=True, exist_ok=True)
    Path('data/images/val2017').mkdir(parents=True, exist_ok=True)
    Path('data/annotations').mkdir(parents=True, exist_ok=True)
    Path('data/splits').mkdir(parents=True, exist_ok=True)
    
    for i in range(50):
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        
        img[0:300, :] = [135, 206, 235]
        img[300:640, :] = [100, 100, 100]
        
        for x in range(0, 640, 40):
            cv2.line(img, (x, 450), (x+20, 450), (255, 255, 255), 3)
        
        num_cars = random.randint(1, 5)
        annotations = []
        
        for j in range(num_cars):
            x = random.randint(50, 500)
            y = random.randint(320, 550)
            w = random.randint(60, 120)
            h = random.randint(40, 80)
            
            color = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
            cv2.rectangle(img, (x, y), (x+w, y+h), color, -1)
            
            cv2.rectangle(img, (x+10, y+5), (x+w-10, y+h//2), (200, 200, 200), -1)
            
            cv2.circle(img, (x+15, y+h-10), 10, (0, 0, 0), -1)
            cv2.circle(img, (x+w-15, y+h-10), 10, (0, 0, 0), -1)
            
            annotations.append({
                'id': j,
                'image_id': i,
                'category_id': random.choice([1, 2, 3, 4, 5, 6, 7, 8]),
                'bbox': [float(x), float(y), float(w), float(h)],
                'area': float(w * h),
                'iscrowd': 0
            })
        
        if i < 40:
            path = f'data/images/train2017/test_{i:012d}.jpg'
        else:
            path = f'data/images/val2017/test_{i:012d}.jpg'
        
        cv2.imwrite(path, img)
    
    print("Test images created!")

def create_annotations():
    print("Creating annotations...")
    
    categories = [
        {'id': 1, 'name': 'person'},
        {'id': 2, 'name': 'bicycle'},
        {'id': 3, 'name': 'car'},
        {'id': 4, 'name': 'motorcycle'},
        {'id': 5, 'name': 'airplane'},
        {'id': 6, 'name': 'bus'},
        {'id': 7, 'name': 'train'},
        {'id': 8, 'name': 'truck'}
    ]
    
    train_images = []
    train_annotations = []
    
    for i in range(40):
        train_images.append({
            'id': i,
            'file_name': f'test_{i:012d}.jpg',
            'width': 640,
            'height': 640
        })
    
    val_images = []
    val_annotations = []
    
    for i in range(40, 50):
        val_images.append({
            'id': i,
            'file_name': f'test_{i:012d}.jpg',
            'width': 640,
            'height': 640
        })
    
    for split, images in [('train', train_images), ('val', val_images)]:
        data = {
            'info': {
                'description': 'Test Vehicle Dataset',
                'version': '1.0',
                'year': 2024
            },
            'licenses': [{'id': 1, 'name': 'Test License'}],
            'categories': categories,
            'images': images,
            'annotations': []
        }
        
        with open(f'data/annotations/instances_{split}2017.json', 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"Created {split} annotations: {len(images)} images")
    
    for split in ['train', 'val', 'test']:
        if split == 'test':
            with open('data/annotations/instances_val2017.json', 'r') as f:
                data = json.load(f)
        else:
            with open(f'data/annotations/instances_{split}2017.json', 'r') as f:
                data = json.load(f)
        
        vehicle_classes = [1, 2, 3, 4, 5, 6, 7, 8]
        filtered_cats = [c for c in data['categories'] if c['id'] in vehicle_classes]
        filtered_anns = [a for a in data['annotations'] if a['category_id'] in vehicle_classes]
        img_ids = set(a['image_id'] for a in filtered_anns)
        filtered_imgs = [i for i in data['images'] if i['id'] in img_ids]
        
        filtered_data = {
            'info': data.get('info', {}),
            'licenses': data.get('licenses', []),
            'categories': filtered_cats,
            'images': filtered_imgs,
            'annotations': filtered_anns
        }
        
        with open(f'data/splits/{split}.json', 'w') as f:
            json.dump(filtered_data, f, indent=2)
        
        print(f"Created {split} split: {len(filtered_imgs)} images, {len(filtered_anns)} annotations")

def create_dataset_yaml():
    import yaml
    
    data_config = {
        'path': 'data',
        'train': 'splits/train.json',
        'val': 'splits/val.json',
        'test': 'splits/test.json',
        'nc': 5,
        'names': ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    }
    
    with open('data/dataset.yaml', 'w') as f:
        yaml.dump(data_config, f)
    
    print("dataset.yaml created")

def main():
    print("=" * 60)
    print("Creating Test Dataset for Vehicle Detection")
    print("=" * 60)
    
    create_test_images()
    create_annotations()
    create_dataset_yaml()
    
    print("\nTest dataset created successfully!")
    print("\nStructure:")
    print("  data/images/train2017/ - 40 images")
    print("  data/images/val2017/ - 10 images")
    print("  data/annotations/ - COCO annotations")
    print("  data/splits/ - train/val/test splits")
    print("  data/dataset.yaml - YOLO config")

if __name__ == "__main__":
    main()