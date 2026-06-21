import torch
import torch.nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import yaml
from pathlib import Path
import random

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


def create_small_dataset_yaml(
    data_dir: str = "data/vehicles",
    output_yaml: str = "data/yolo_small_dataset.yaml",
    subset_size: int = 500
):
    from pathlib import Path
    import json
    
    ann_file = Path(data_dir) / 'train' / 'annotations' / 'annotations.json'
    if not ann_file.exists():
        raise FileNotFoundError(f"Annotations not found: {ann_file}")
    
    with open(ann_file, 'r') as f:
        data = json.load(f)
    
    images = data['images']
    random.seed(42)
    selected = random.sample(images, min(subset_size, len(images)))
    selected_ids = set(img['id'] for img in selected)
    
    anns = [ann for ann in data['annotations'] if ann['image_id'] in selected_ids]
    
    yaml_config = {
        'path': str(Path(data_dir).absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'val/images',
        'nc': 5,
        'names': ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    }
    
    with open(output_yaml, 'w') as f:
        yaml.dump(yaml_config, f, default_flow_style=False)
    
    print(f"YAML created: {output_yaml}")
    print(f"   Selected: {len(selected)} images")
    print(f"   Annotations: {len(anns)}")
    
    return output_yaml


def train_yolo_small(
    model_type: str = "yolo11n",
    data_yaml: str = "data/yolo_small_dataset.yaml",
    epochs: int = 10,
    img_size: int = 640,
    batch_size: int = 8,
    device: str = "0",
    project_dir: str = "outputs/yolo_small"
):
    print("=" * 60)
    print(f"TRAINING YOLO {model_type} on SMALL DATASET")
    print("=" * 60)
    
    batch_map = {
        'yolo11n': 16, 'yolo11s': 12, 'yolo11m': 8, 'yolo11l': 6, 'yolo11x': 4,
        'yolov8n': 16, 'yolov8s': 12, 'yolov8m': 8, 'yolov8l': 6, 'yolov8x': 4,
        'yolov10n': 16, 'yolov10s': 12, 'yolov10m': 8, 'yolov10l': 6, 'yolov10x': 4
    }
    batch = batch_map.get(model_type, 8)
    
    if not Path(data_yaml).exists():
        print(f"YAML not found: {data_yaml}")
        print("   Creating automatically...")
        data_yaml = create_small_dataset_yaml(subset_size=500)
    
    print(f"Loading {model_type}.pt...")
    model = YOLO(f'{model_type}.pt')
    
    print(f"Starting training on {device}...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        device=device,
        workers=0,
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
        patience=20,
        verbose=True
    )
    
    model_path = Path('models/weights')
    model_path.mkdir(parents=True, exist_ok=True)
    
    best_path = Path(f'{project_dir}/{model_type}/weights/best.pt')
    if best_path.exists():
        import shutil
        shutil.copy(best_path, model_path / f'{model_type}_small.pt')
        print(f"Model saved: {model_path / f'{model_type}_small.pt'}")
    
    print("\nResults:")
    if hasattr(results, 'results_dict'):
        print(f"  mAP@0.5: {results.results_dict.get('metrics/mAP_0.5', 'N/A')}")
        print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP_0.5:0.95', 'N/A')}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='yolo11n')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--subset', type=int, default=500)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--data', type=str, default='data/yolo_small_dataset.yaml')
    
    args = parser.parse_args()
    
    create_small_dataset_yaml(
        data_dir="data/vehicles",
        output_yaml=args.data,
        subset_size=args.subset
    )
    
    train_yolo_small(
        model_type=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        device=args.device
    )