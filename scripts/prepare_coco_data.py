import json
import os
import shutil
from pathlib import Path
import random
from tqdm import tqdm
import numpy as np

def prepare_coco_dataset(
    coco_path: str = "data",
    output_path: str = "data/vehicles",
    vehicle_classes: list = [2, 3, 5, 7],
    val_split: float = 0.15,
    seed: int = 42
):
    
    random.seed(seed)
    np.random.seed(seed)
    
    coco_ann = Path(coco_path) / "annotations"
    coco_images = Path(coco_path) / "images"
    output_dir = Path(output_path)
    
    for split in ['train', 'val', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'annotations').mkdir(parents=True, exist_ok=True)
    
    class_mapping = {
        2: 4,
        3: 0,
        4: 3,
        5: 1,
        7: 2,
    }
    
    class_names = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    
    ann_file = coco_ann / 'instances_train2017.json'
    if not ann_file.exists():
        print(f"{ann_file} not found!")
        return
    
    print(f"Processing train...")
    
    with open(ann_file, 'r') as f:
        train_data = json.load(f)
    
    categories = [
        cat for cat in train_data['categories'] 
        if cat['id'] in vehicle_classes
    ]
    
    id_mapping = {}
    for cat in categories:
        id_mapping[cat['id']] = class_mapping.get(cat['id'], 0)
    
    for cat in categories:
        cat['name'] = class_names[id_mapping[cat['id']]]
        cat['id'] = id_mapping[cat['id']]
    
    filtered_anns = []
    for ann in train_data['annotations']:
        if ann['category_id'] in vehicle_classes:
            ann_copy = ann.copy()
            ann_copy['category_id'] = id_mapping[ann['category_id']]
            filtered_anns.append(ann_copy)
    
    img_ids = set(ann['image_id'] for ann in filtered_anns)
    filtered_images = [
        img for img in train_data['images'] 
        if img['id'] in img_ids
    ]
    
    print(f"  Copying {len(filtered_images)} train images...")
    for img in tqdm(filtered_images):
        src = coco_images / 'train2017' / img['file_name']
        dst = output_dir / 'train' / 'images' / img['file_name']
        if src.exists():
            shutil.copy2(src, dst)
    
    train_json = {
        'info': train_data.get('info', {}),
        'licenses': train_data.get('licenses', []),
        'categories': categories,
        'images': filtered_images,
        'annotations': filtered_anns
    }
    
    with open(output_dir / 'train' / 'annotations' / 'annotations.json', 'w') as f:
        json.dump(train_json, f, indent=2)
    
    print(f"train: {len(filtered_images)} images, {len(filtered_anns)} annotations")
    
    images = filtered_images.copy()
    random.shuffle(images)
    split_idx = int(len(images) * (1 - val_split))
    
    train_images = images[:split_idx]
    val_images = images[split_idx:]
    
    def save_split(images, name):
        img_ids = set(img['id'] for img in images)
        anns = [ann for ann in filtered_anns if ann['image_id'] in img_ids]
        
        print(f"  Copying {len(images)} {name} images...")
        for img in tqdm(images):
            src = coco_images / 'train2017' / img['file_name']
            dst = output_dir / name / 'images' / img['file_name']
            if src.exists():
                shutil.copy2(src, dst)
        
        split_data = {
            'info': train_data.get('info', {}),
            'licenses': train_data.get('licenses', []),
            'categories': categories,
            'images': images,
            'annotations': anns
        }
        
        with open(output_dir / name / 'annotations' / 'annotations.json', 'w') as f:
            json.dump(split_data, f, indent=2)
        
        print(f"{name}: {len(images)} images, {len(anns)} annotations")
    
    save_split(train_images, 'train')
    save_split(val_images, 'val')
    
    val_ann = coco_ann / 'instances_val2017.json'
    if val_ann.exists():
        print(f"\nProcessing test from val2017...")
        
        with open(val_ann, 'r') as f:
            val_data = json.load(f)
        
        test_anns = []
        for ann in val_data['annotations']:
            if ann['category_id'] in vehicle_classes:
                ann_copy = ann.copy()
                ann_copy['category_id'] = id_mapping[ann['category_id']]
                test_anns.append(ann_copy)
        
        test_img_ids = set(ann['image_id'] for ann in test_anns)
        test_images = [
            img for img in val_data['images'] 
            if img['id'] in test_img_ids
        ]
        
        print(f"  Copying {len(test_images)} test images...")
        for img in tqdm(test_images):
            src = coco_images / 'val2017' / img['file_name']
            dst = output_dir / 'test' / 'images' / img['file_name']
            if src.exists():
                shutil.copy2(src, dst)
        
        test_categories = [
            cat for cat in val_data['categories'] 
            if cat['id'] in vehicle_classes
        ]
        for cat in test_categories:
            cat['name'] = class_names[id_mapping[cat['id']]]
            cat['id'] = id_mapping[cat['id']]
        
        test_data = {
            'info': val_data.get('info', {}),
            'licenses': val_data.get('licenses', []),
            'categories': test_categories,
            'images': test_images,
            'annotations': test_anns
        }
        
        with open(output_dir / 'test' / 'annotations' / 'annotations.json', 'w') as f:
            json.dump(test_data, f, indent=2)
        
        print(f"test: {len(test_images)} images, {len(test_anns)} annotations")
    
    print(f"\nDataset prepared in {output_dir}")
    print(f"Classes: {class_names}")
    
    print("\nConverting to YOLO format...")
    
    for split in ['train', 'val', 'test']:
        ann_file = output_dir / split / 'annotations' / 'annotations.json'
        if not ann_file.exists():
            continue
        
        with open(ann_file, 'r') as f:
            data = json.load(f)
        
        labels_dir = output_dir / split / 'labels'
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        img_to_anns = {}
        for ann in data['annotations']:
            img_id = ann['image_id']
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)
        
        for img in tqdm(data['images'], desc=f"  {split} labels"):
            anns = img_to_anns.get(img['id'], [])
            if not anns:
                continue
            
            label_file = labels_dir / (Path(img['file_name']).stem + '.txt')
            
            with open(label_file, 'w') as f:
                for ann in anns:
                    x, y, w, h = ann['bbox']
                    img_w = img['width']
                    img_h = img['height']
                    x_center = (x + w/2) / img_w
                    y_center = (y + h/2) / img_h
                    width_norm = w / img_w
                    height_norm = h / img_h
                    class_id = ann['category_id']
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}\n")
        
        print(f"  {split}: labels created in {labels_dir}")
    
    print("\nYOLO format ready!")

if __name__ == "__main__":
    prepare_coco_dataset()