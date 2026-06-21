import torch
import torchvision
from transformers import DetrForObjectDetection, DetrImageProcessor, DetrConfig
from torch.utils.data import DataLoader, Dataset, Subset
import json
import cv2
import numpy as np
from pathlib import Path
import time
import random

torch.backends.cudnn.benchmark = True


class COCOVehicleDataset(Dataset):
    
    CLASSES = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    
    def __init__(self, data_dir, split='train', img_size=800):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        
        ann_file = self.data_dir / split / 'annotations' / 'annotations.json'
        if not ann_file.exists():
            raise FileNotFoundError(f"Annotations not found: {ann_file}")
        
        with open(ann_file, 'r') as f:
            self.data = json.load(f)
        
        self.images = self.data['images']
        
        self.img_to_anns = {}
        for ann in self.data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = self.data_dir / self.split / 'images' / img_info['file_name']
        
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        anns = self.img_to_anns.get(img_info['id'], [])
        boxes = []
        labels = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 0 and h > 0:
                x = x * self.img_size / width
                y = y * self.img_size / height
                w = w * self.img_size / width
                h = h * self.img_size / height
                boxes.append([x, y, x + w, y + h])
                labels.append(ann['category_id'] + 1)
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        
        if len(boxes) > 0:
            boxes[:, 0] /= self.img_size
            boxes[:, 1] /= self.img_size
            boxes[:, 2] /= self.img_size
            boxes[:, 3] /= self.img_size
        
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image_tensor,
            'boxes': boxes,
            'labels': labels,
            'image_id': img_info['id'],
            'orig_size': (height, width)
        }


def collate_fn(batch):
    images = torch.stack([item['image'] for item in batch])
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    image_ids = [item['image_id'] for item in batch]
    orig_sizes = [item['orig_size'] for item in batch]
    
    return {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'image_ids': image_ids,
        'orig_sizes': orig_sizes
    }


def train_detr_small(
    data_dir: str = "data/vehicles",
    epochs: int = 10,
    batch_size: int = 2,
    subset_size: int = 500,
    lr: float = 1e-4,
    img_size: int = 640,
    device: str = "cuda",
    output_dir: str = "outputs/detr_small"
):
    print("=" * 60)
    print("TRAINING DETR on SMALL DATASET")
    print("=" * 60)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    num_classes = 5
    config = DetrConfig.from_pretrained('facebook/detr-resnet-50')
    config.num_labels = num_classes + 1
    
    print(f"Initializing model with {config.num_labels} classes...")
    
    model = DetrForObjectDetection.from_pretrained(
        'facebook/detr-resnet-50',
        config=config,
        ignore_mismatched_sizes=True
    )
    model.to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )
    
    full_dataset = COCOVehicleDataset(data_dir, 'train', img_size)
    
    indices = list(range(min(subset_size, len(full_dataset))))
    train_dataset = Subset(full_dataset, indices)
    
    val_dataset = COCOVehicleDataset(data_dir, 'val', img_size)
    val_indices = list(range(min(100, len(val_dataset))))
    val_dataset = Subset(val_dataset, val_indices)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False
    )
    
    print(f"\nTrain: {len(train_dataset)} images, {len(train_loader)} batches")
    print(f"Val: {len(val_dataset)} images, {len(val_loader)} batches")
    print(f"Batch size: {batch_size}")
    print("=" * 60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        print(f"\nEpoch {epoch+1}/{epochs}...")
        start_time = time.time()
        
        for i, batch in enumerate(train_loader):
            images = batch['images'].to(device)
            
            targets = []
            for j in range(len(batch['boxes'])):
                target = {
                    'class_labels': batch['labels'][j].to(device),
                    'boxes': batch['boxes'][j].to(device)
                }
                targets.append(target)
            
            outputs = model(images, labels=targets)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if (i + 1) % 5 == 0:
                elapsed = time.time() - start_time
                print(f"  Batch {i+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")
        
        avg_train_loss = train_loss / len(train_loader)
        epoch_time = time.time() - start_time
        
        print(f"\n  Epoch {epoch+1} completed in {epoch_time:.1f}s")
        print(f"  Avg Train Loss: {avg_train_loss:.4f}")
        
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['images'].to(device)
                targets = []
                for j in range(len(batch['boxes'])):
                    target = {
                        'class_labels': batch['labels'][j].to(device),
                        'boxes': batch['boxes'][j].to(device)
                    }
                    targets.append(target)
                
                outputs = model(images, labels=targets)
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        print(f"  Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"  Best model saved! Loss: {best_loss:.4f}")
    
    model_path = Path('models/weights/detr_small.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"\nFinal model saved to {model_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--subset', type=int, default=500)
    parser.add_argument('--img_size', type=int, default=640)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--data', type=str, default='data/vehicles')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    train_detr_small(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        subset_size=args.subset,
        lr=args.lr,
        img_size=args.img_size,
        device=args.device
    )