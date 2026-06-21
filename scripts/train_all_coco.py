import subprocess
import sys

def run_command(cmd):
    print(f"\n{'='*60}")
    print(f"Running: {cmd}")
    print('='*60)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"Errors:\n{result.stderr}")
    return result.returncode == 0

def train_all_coco(epochs=50):
    models = [
        ('YOLO11n', f'python scripts/train_yolo_coco.py --model yolo11n --epochs {epochs}'),
        ('YOLOv8m', f'python scripts/train_yolo_coco.py --model yolov8m --epochs {epochs}'),
        ('YOLOv8l', f'python scripts/train_yolo_coco.py --model yolov8l --epochs {epochs}'),
        ('DETR', f'python scripts/train_detr_coco.py --epochs {epochs} --batch 4'),
        ('Faster R-CNN', f'python scripts/train_faster_rcnn_coco.py --epochs {epochs} --batch 4'),
        ('RetinaNet', f'python scripts/train_retinanet_coco.py --epochs {epochs} --batch 4'),
    ]
    
    results = {}
    for name, cmd in models:
        print(f"\nTraining {name}...")
        success = run_command(cmd)
        results[name] = success
    
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for name, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"{status}: {name}")
    print("=" * 60)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()
    
    train_all_coco(args.epochs)