import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torch.utils.data import DataLoader
from pathlib import Path
import json
import cv2
import numpy as np
import sys
import time

torch.backends.cudnn.benchmark = True


class COCOVehicleDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir) / split
        ann_file = self.data_dir / 'annotations' / 'annotations.json'
        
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
        img_path = self.data_dir / 'images' / img_info['file_name']
        
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image = cv2.resize(image, (800, 600))
        height, width = image.shape[:2]
        
        anns = self.img_to_anns.get(img_info['id'], [])
        boxes = []
        labels = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w > 0 and h > 0:
                x = x * 800 / img_info['width']
                y = y * 600 / img_info['height']
                w = w * 800 / img_info['width']
                h = h * 600 / img_info['height']
                boxes.append([x, y, x + w, y + h])
                labels.append(ann['category_id'] + 1)
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx]),
            'area': (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64)
        }
        
        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def train_faster_rcnn_coco(
    data_dir: str = "data/vehicles",
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 0.005,
    device: str = "cuda",
    output_dir: str = "outputs/faster_rcnn_coco"
):
    print("=" * 60)
    print("TRAINING Faster R-CNN on COCO")
    print("=" * 60)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    )
    
    num_classes = 6
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    
    model.to(device)
    
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=0.0005
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    train_dataset = COCOVehicleDataset(data_dir, 'train')
    val_dataset = COCOVehicleDataset(data_dir, 'val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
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
        
        print(f"\nEpoch {epoch+1}/{epochs}...")
        sys.stdout.flush()
        
        start_time = time.time()
        
        for i, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            train_loss += losses.item()
            
            if i % 10 == 0:
                elapsed = time.time() - start_time
                it_per_sec = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"  Batch {i+1}/{len(train_loader)} | Loss: {losses.item():.4f} | Avg: {train_loss/(i+1):.4f} | Speed: {it_per_sec:.2f} it/s", end='\r')
                sys.stdout.flush()
        
        avg_train_loss = train_loss / len(train_loader)
        epoch_time = time.time() - start_time
        
        print(f"\n Epoch {epoch+1} finished in {epoch_time:.1f}s. Avg Train Loss: {avg_train_loss:.4f}")
        
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                val_loss += losses.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), output_dir / 'best_model.pth')
            print(f"Best model saved! Loss: {best_loss:.4f}")
        
        scheduler.step()
    
    model_path = Path('models/weights/faster_rcnn_coco.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"Final model saved to {model_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    train_faster_rcnn_coco(
        epochs=args.epochs,
        batch_size=args.batch,
        device=args.device
    )