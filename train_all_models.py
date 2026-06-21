import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime
import torch
import numpy as np
from loguru import logger

sys.path.append(str(Path(__file__).parent))

from src.models.model_factory import create_model
from src.data.dataset import VehicleDataset, get_transforms, collate_fn
from src.training.trainer import Trainer
from src.utils.logger import setup_logger

setup_logger(log_file="logs/training.log")
logger.info("=" * 60)
logger.info("STARTING FULL TRAINING - ALL MODELS")
logger.info("=" * 60)


def create_dataloaders(data_dir: str = "data", img_size: int = 640, batch_size: int = 8):
    
    splits_dir = Path(data_dir) / "splits"
    if not (splits_dir / "train.json").exists():
        logger.error("Data not found! Run: python scripts/download_data.py")
        return None, None
    
    train_dataset = VehicleDataset(
        img_dir=Path(data_dir) / "images",
        ann_file=str(splits_dir / "train.json"),
        transforms=get_transforms("train", img_size),
        img_size=img_size
    )
    
    val_dataset = VehicleDataset(
        img_dir=Path(data_dir) / "images",
        ann_file=str(splits_dir / "val.json"),
        transforms=get_transforms("val", img_size),
        img_size=img_size
    )
    
    logger.info(f"Train: {len(train_dataset)} images")
    logger.info(f"Val: {len(val_dataset)} images")
    
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_yolo(model_type: str = "yolo11n"):
    logger.info(f"\n{'='*60}")
    logger.info(f"Training {model_type}")
    logger.info(f"{'='*60}")
    
    from ultralytics import YOLO
    import yaml
    
    data_config = {
        'path': 'data',
        'train': 'splits/train.json',
        'val': 'splits/val.json',
        'test': 'splits/val.json',
        'nc': 5,
        'names': ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    }
    with open('data/dataset.yaml', 'w') as f:
        yaml.dump(data_config, f)
    
    if 'n' in model_type:
        batch = 16
    elif 'm' in model_type:
        batch = 8
    elif 'l' in model_type:
        batch = 6
    elif 'x' in model_type:
        batch = 4
    else:
        batch = 8
    
    model = YOLO(f'{model_type}.pt')
    
    results = model.train(
        data='data/dataset.yaml',
        epochs=50,
        imgsz=640,
        batch=batch,
        device=0,
        workers=4,
        project='outputs/yolo',
        name=model_type,
        exist_ok=True,
        verbose=True,
        augment=True,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0
    )
    
    logger.info(f"{model_type} training completed!")
    logger.info(f"mAP@0.5: {results.results_dict.get('metrics/mAP_0.5', 'N/A')}")
    logger.info(f"mAP@0.5:0.95: {results.results_dict.get('metrics/mAP_0.5:0.95', 'N/A')}")
    
    model_path = Path('models/weights')
    model_path.mkdir(parents=True, exist_ok=True)
    
    best_path = Path(f'outputs/yolo/{model_type}/weights/best.pt')
    if best_path.exists():
        import shutil
        shutil.copy(best_path, model_path / f'{model_type}_vehicle.pt')
        logger.info(f"Model saved to {model_path / f'{model_type}_vehicle.pt'}")
    
    return results


def train_faster_rcnn():
    logger.info(f"\n{'='*60}")
    logger.info("Training Faster R-CNN")
    logger.info(f"{'='*60}")
    
    train_loader, val_loader = create_dataloaders(batch_size=4, img_size=800)
    if train_loader is None:
        return None
    
    model = create_model('faster_rcnn', num_classes=6, device='cuda')
    
    optimizer = torch.optim.SGD(
        model.model.parameters(),
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005
    )
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    trainer = Trainer(
        model=model.model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        use_amp=True,
        experiment_name='faster_rcnn'
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        save_dir='checkpoints/faster_rcnn',
        early_stopping_patience=10
    )
    
    logger.info("Faster R-CNN training completed!")
    
    model_path = Path('models/weights/faster_rcnn_vehicle.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    return results


def train_detr():
    logger.info(f"\n{'='*60}")
    logger.info("Training DETR")
    logger.info(f"{'='*60}")
    
    train_loader, val_loader = create_dataloaders(batch_size=4, img_size=800)
    if train_loader is None:
        return None
    
    model = create_model('detr', device='cuda', conf_thresh=0.7)
    
    optimizer = torch.optim.AdamW(
        model.model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    trainer = Trainer(
        model=model.model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        use_amp=True,
        experiment_name='detr'
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        save_dir='checkpoints/detr',
        early_stopping_patience=10
    )
    
    logger.info("DETR training completed!")
    
    model_path = Path('models/weights/detr_vehicle.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    return results


def train_retinanet():
    logger.info(f"\n{'='*60}")
    logger.info("Training RetinaNet")
    logger.info(f"{'='*60}")
    
    train_loader, val_loader = create_dataloaders(batch_size=4, img_size=800)
    if train_loader is None:
        return None
    
    model = create_model('retinanet', num_classes=6, device='cuda')
    
    optimizer = torch.optim.AdamW(
        model.model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    trainer = Trainer(
        model=model.model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        use_amp=True,
        experiment_name='retinanet'
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        save_dir='checkpoints/retinanet',
        early_stopping_patience=10
    )
    
    logger.info("RetinaNet training completed!")
    
    model_path = Path('models/weights/retinanet_vehicle.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    return results


def train_centernet():
    logger.info(f"\n{'='*60}")
    logger.info("Training CenterNet")
    logger.info(f"{'='*60}")
    
    train_loader, val_loader = create_dataloaders(batch_size=8, img_size=512)
    if train_loader is None:
        return None
    
    model = create_model('centernet', num_classes=5, device='cuda')
    
    params = list(model.backbone.parameters()) + \
             list(model.heatmap_head.parameters()) + \
             list(model.offset_head.parameters()) + \
             list(model.size_head.parameters())
    
    optimizer = torch.optim.Adam(params, lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    trainer = Trainer(
        model=model.model,
        optimizer=optimizer,
        scheduler=scheduler,
        device='cuda',
        use_amp=True,
        experiment_name='centernet'
    )
    
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        save_dir='checkpoints/centernet',
        early_stopping_patience=10
    )
    
    logger.info("CenterNet training completed!")
    
    model_path = Path('models/weights/centernet_vehicle.pth')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")
    
    return results


def train_all_models(models_to_train: list = None):
    
    if models_to_train is None:
        models_to_train = ['yolo11n', 'yolov8m', 'yolov8l', 'faster_rcnn', 'detr', 'retinanet', 'centernet']
    
    results = {}
    
    for model_type in ['yolo11n', 'yolov8m', 'yolov8l']:
        if model_type in models_to_train:
            try:
                results[model_type] = train_yolo(model_type)
            except Exception as e:
                logger.error(f"{model_type} training failed: {e}")
                results[model_type] = {'error': str(e)}
    
    if 'faster_rcnn' in models_to_train:
        try:
            results['faster_rcnn'] = train_faster_rcnn()
        except Exception as e:
            logger.error(f"Faster R-CNN training failed: {e}")
            results['faster_rcnn'] = {'error': str(e)}
    
    if 'detr' in models_to_train:
        try:
            results['detr'] = train_detr()
        except Exception as e:
            logger.error(f"DETR training failed: {e}")
            results['detr'] = {'error': str(e)}
    
    if 'retinanet' in models_to_train:
        try:
            results['retinanet'] = train_retinanet()
        except Exception as e:
            logger.error(f"RetinaNet training failed: {e}")
            results['retinanet'] = {'error': str(e)}
    
    if 'centernet' in models_to_train:
        try:
            results['centernet'] = train_centernet()
        except Exception as e:
            logger.error(f"CenterNet training failed: {e}")
            results['centernet'] = {'error': str(e)}
    
    summary_path = Path('outputs/experiments/training_summary.json')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'models': {}
    }
    
    for name, result in results.items():
        if isinstance(result, dict) and 'error' in result:
            summary['models'][name] = {'status': 'failed', 'error': result['error']}
        else:
            summary['models'][name] = {'status': 'success'}
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info("=" * 60)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 60)
    for name, result in results.items():
        if isinstance(result, dict) and 'error' in result:
            logger.error(f"{name}: FAILED - {result['error']}")
        else:
            logger.info(f"{name}: SUCCESS")
    
    logger.info(f"Summary saved to {summary_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train all models")
    parser.add_argument('--models', nargs='+', 
                       default=['yolo11n', 'yolov8m', 'yolov8l', 'faster_rcnn', 'detr', 'retinanet', 'centernet'],
                       help='Models to train')
    parser.add_argument('--fast', action='store_true', help='Fast training')
    
    args = parser.parse_args()
    
    if args.fast:
        logger.warning("FAST TRAINING MODE - reduced epochs")
    
    train_all_models(args.models)