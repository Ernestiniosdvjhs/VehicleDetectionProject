import torch
import torchvision
from transformers import DetrForObjectDetection, DetrImageProcessor, DetrConfig
from torch.utils.data import DataLoader, Dataset
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


class COCOVehicleDataset(Dataset):
    
    CLASSES = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    
    def __init__(self, data_dir, split='train', img_size=800):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        
        ann_file = self.data_dir / split / 'annotations' / 'annotations.json'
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
        
        anns = self.img_to_anns.get(img_info['id'], [])
        boxes = []
        labels = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h])
                labels.append(ann['category_id'] + 1)
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        
        if len(boxes) > 0:
            boxes[:, 0] /= width
            boxes[:, 1] /= height
            boxes[:, 2] /= width
            boxes[:, 3] /= height
        
        image = cv2.resize(image, (self.img_size, self.img_size))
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


def train_detr_coco(
    data_dir: str = "data/vehicles",
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    img_size: int = 800,
    device: str = "cuda",
    output_dir: str = "outputs/detr_coco"
):
    print("=" * 60)
    print("TRAINING DETR on COCO")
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
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    train_dataset = COCOVehicleDataset(data_dir, 'train', img_size)
    val_dataset = COCOVehicleDataset(data_dir, 'val', img_size)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Train: {len(train_dataset)} images")
    print(f"Val: {len(val_dataset)} images")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in progress_bar:
            images = batch['images'].to(device)
            
            targets = []
            for i in range(len(batch['boxes'])):
                target = {
                    'class_labels': batch['labels'][i].to(device),
                    'boxes': batch['boxes'][i].to(device)
                }
                targets.append(target)
            
            outputs = model(images, labels=targets)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                images = batch['images'].to(device)
                targets = []
                for i in range(len(batch['boxes'])):
                    target = {
                        'class_labels': batch['labels'][i].to(device),
                        'boxes': batch['boxes'][i].to(device)
                    }
                    targets.append(target)
                
                outputs = model(images, labels=targets)
                val_loss += outputs.loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"Best model saved! Loss: {best_loss:.4f}")
        
        scheduler.step()
    
    model_path = Path('models/weights/detr_coco.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Final model saved to {model_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    train_detr_coco(
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        device=args.device
    )