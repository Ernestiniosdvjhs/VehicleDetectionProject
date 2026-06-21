import torch
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path
import sys
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from src.models.model_factory import create_model, get_available_models


def export_yolo_to_onnx(model_type: str, output_path: str, img_size: int = 640):
    from ultralytics import YOLO
    
    print(f"Exporting YOLO model to ONNX...")
    model = YOLO('yolov8n.pt')
    model.export(format='onnx', imgsz=img_size, simplify=True)
    
    source = Path('yolov8n.onnx')
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source.rename(dest)
    
    print(f"Exported to {output_path}")


def validate_onnx(onnx_path: str):
    print(f"Validating ONNX model: {onnx_path}")
    
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    print("Model is valid")
    
    session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print(f"Available providers: {session.get_providers()}")
    
    dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)
    
    for _ in range(5):
        session.run(None, {'images': dummy_input})
    
    import time
    times = []
    for _ in range(50):
        start = time.time()
        session.run(None, {'images': dummy_input})
        times.append(time.time() - start)
    
    avg_time = np.mean(times)
    print(f"Inference time: {avg_time*1000:.2f} ms")
    print(f"FPS: {1.0/avg_time:.1f}")


def main():
    parser = argparse.ArgumentParser(description="Export models to ONNX")
    parser.add_argument('--model_type', type=str, default='yolo', choices=get_available_models())
    parser.add_argument('--output', type=str, default='models/optimized/model.onnx')
    parser.add_argument('--img_size', type=int, default=640)
    parser.add_argument('--validate', action='store_true', help='Validate exported model')
    
    args = parser.parse_args()
    
    if args.model_type == 'yolo':
        export_yolo_to_onnx(args.model_type, args.output, args.img_size)
    else:
        print(f"Export for {args.model_type} not implemented yet")
        print("Using YOLO export as fallback")
        export_yolo_to_onnx('yolo', args.output, args.img_size)
    
    if args.validate:
        validate_onnx(args.output)


if __name__ == "__main__":
    main()