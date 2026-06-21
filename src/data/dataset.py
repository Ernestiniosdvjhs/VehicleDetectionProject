import os
import json
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class VehicleDataset(Dataset):
    
    CLASSES = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(CLASSES)}
    
    def __init__(
        self,
        img_dir: str,
        ann_file: str,
        transforms: Optional[A.Compose] = None,
        img_size: int = 640
    ):
        self.img_dir = Path(img_dir)
        self.transforms = transforms
        self.img_size = img_size
        
        with open(ann_file, 'r') as f:
            self.annotations = json.load(f)
        
        self.images = self.annotations['images']
        self.categories = self.annotations['categories']
        self.annotations_data = self._build_annotations()
        
        self.valid_images = self._filter_vehicle_images()
    
    def _build_annotations(self) -> Dict[int, List]:
        anns_by_image = {}
        for ann in self.annotations['annotations']:
            img_id = ann['image_id']
            if img_id not in anns_by_image:
                anns_by_image[img_id] = []
            anns_by_image[img_id].append(ann)
        return anns_by_image
    
    def _filter_vehicle_images(self) -> List[Dict]:
        vehicle_cat_ids = [cat['id'] for cat in self.categories 
                          if cat['name'] in self.CLASSES]
        
        valid = []
        for img in self.images:
            anns = self.annotations_data.get(img['id'], [])
            if any(ann['category_id'] in vehicle_cat_ids for ann in anns):
                valid.append(img)
        return valid
    
    def __len__(self) -> int:
        return len(self.valid_images)
    
    def __getitem__(self, idx: int) -> Dict:
        img_info = self.valid_images[idx]
        img_path = self.img_dir / img_info['file_name']
        
        image = cv2.imread(str(img_path))
        if image is None:
            img_path = self.img_dir / 'train2017' / img_info['file_name']
            image = cv2.imread(str(img_path))
        
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        anns = self.annotations_data.get(img_info['id'], [])
        boxes = []
        labels = []
        
        for ann in anns:
            cat_name = next(cat['name'] for cat in self.categories 
                          if cat['id'] == ann['category_id'])
            if cat_name in self.CLASSES:
                x, y, w, h = ann['bbox']
                boxes.append([x, y, x + w, y + h])
                labels.append(self.CLASS_TO_IDX[cat_name])
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        if self.transforms:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                labels=labels
            )
            image = transformed['image']
            boxes = np.array(transformed['bboxes'], dtype=np.float32)
            labels = np.array(transformed['labels'], dtype=np.int64)
        
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        boxes = torch.from_numpy(boxes)
        labels = torch.from_numpy(labels)
        
        return {
            'image': image,
            'boxes': boxes,
            'labels': labels,
            'image_id': img_info['id'],
            'image_path': str(img_path)
        }


def get_transforms(mode: str = 'train', img_size: int = 640) -> A.Compose:
    
    if mode == 'train':
        return A.Compose([
            A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.7, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=0.5),
                A.MotionBlur(blur_limit=5, p=0.5),
            ], p=0.3),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            ], p=0.3),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))
    
    else:
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def collate_fn(batch: List[Dict]) -> Dict:
    images = torch.stack([item['image'] for item in batch])
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    image_ids = [item['image_id'] for item in batch]
    image_paths = [item['image_path'] for item in batch]
    
    return {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'image_ids': image_ids,
        'image_paths': image_paths
    }