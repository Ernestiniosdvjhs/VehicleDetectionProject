import torch
import torch.nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import yaml
from pathlib import Path

torch.serialization.add_safe_globals([
    DetectionModel,
    torch.nn.modules.container.Sequential,
    torch.nn.modules.conv.Conv2d,
    torch.nn.modules.batchnorm.BatchNorm2d,
    torch.nn.modules.activation.SiLU,
    torch.nn.modules.activation.ReLU,
    torch.nn.modules.pooling.MaxPool2d,
    torch.nn.modules.upsampling.Upsample,
    torch.nn.modules.linear.Linear,
    torch.nn.modules.dropout.Dropout,
    torch.nn.modules.normalization.LayerNorm,
    torch.nn.modules.conv.ConvTranspose2d,
])

def train_yolo_coco(
    model_type: str = "yolo11n",
    data_yaml: str = "data/yolo_dataset.yaml",
    epochs: int = 100,
    img_size: int = 640,
    batch_size: int = 16,
    device: str = "0",
    project_dir: str = "outputs/yolo_coco"
):
    print("=" * 60)
    print(f"Training YOLO {model_type} on COCO")
    print("=" * 60)
    
    batch_map = {
        'yolo11n': 16, 'yolo11s': 12, 'yolo11m': 8, 'yolo11l': 6, 'yolo11x': 4,
        'yolov8n': 16, 'yolov8s': 12, 'yolov8m': 8, 'yolov8l': 6, 'yolov8x': 4,
        'yolov10n': 16, 'yolov10s': 12, 'yolov10m': 8, 'yolov10l': 6, 'yolov10x': 4
    }
    batch = batch_map.get(model_type, 8)
    
    model = YOLO(f'{model_type}.pt')
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        device=device,
        workers=4,
        project=project_dir,
        name=model_type,
        exist_ok=True,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        augment=True,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        patience=50,
        verbose=True
    )
    
    model_path = Path('models/weights')
    model_path.mkdir(parents=True, exist_ok=True)
    
    best_path = Path(f'{project_dir}/{model_type}/weights/best.pt')
    if best_path.exists():
        import shutil
        shutil.copy(best_path, model_path / f'{model_type}_coco.pt')
        print(f"Model saved: {model_path / f'{model_type}_coco.pt'}")
    
    print("\nResults:")
    print(f"  mAP@0.5: {results.results_dict.get('metrics/mAP_0.5', 'N/A')}")
    print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP_0.5:0.95', 'N/A')}")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='yolo11n')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--data', type=str, default='data/yolo_dataset.yaml')
    parser.add_argument('--all', action='store_true', help='Train all models')
    
    args = parser.parse_args()
    
    if args.all:
        models = ['yolo11n', 'yolo11s', 'yolo11m', 'yolov8m', 'yolov8l']
        for m in models:
            try:
                train_yolo_coco(
                    model_type=m,
                    data_yaml=args.data,
                    epochs=args.epochs,
                    batch_size=8,
                    device=args.device
                )
            except Exception as e:
                print(f"Error training {m}: {e}")
    else:
        train_yolo_coco(
            model_type=args.model,
            data_yaml=args.data,
            epochs=args.epochs,
            batch_size=args.batch,
            device=args.device
        )