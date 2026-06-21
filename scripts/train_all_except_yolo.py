import subprocess
import sys
from pathlib import Path

def run_command(cmd):
    print(f"\n{'='*60}")
    print(f"Running: {cmd}")
    print('='*60)
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(f"Errors:\n{result.stderr}")
    return result.returncode == 0

def train_all_except_yolo(epochs=50, batch_size=4):
    models = [
        ('DETR', f'python scripts/train_detr_coco.py --epochs {epochs} --batch {batch_size}'),
        ('Faster R-CNN', f'python scripts/train_faster_rcnn_coco.py --epochs {epochs} --batch {batch_size}'),
        ('RetinaNet', f'python scripts/train_retinanet_coco.py --epochs {epochs} --batch {batch_size}'),
    ]
    
    results = {}
    for name, cmd in models:
        print(f"\nTraining {name}...")
        success = run_command(cmd)
        results[name] = success
    
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY (EXCLUDING YOLO)")
    print("=" * 60)
    for name, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"{status}: {name}")
    print("=" * 60)
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train all models except YOLO")
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=4, help='Batch size')
    parser.add_argument('--device', type=str, default='cuda', help='Device: cuda or cpu')
    args = parser.parse_args()
    
    train_all_except_yolo(epochs=args.epochs, batch_size=args.batch)