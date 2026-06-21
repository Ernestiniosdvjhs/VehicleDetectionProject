import json
import time
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2

sys.path.append(str(Path(__file__).parent.parent))

from src.models.model_factory import create_model, get_available_models
from src.inference.postprocess import PostProcessor
from src.utils.logger import get_logger

logger = get_logger("experiments")


def create_test_image() -> np.ndarray:
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    
    cv2.rectangle(img, (100, 100), (250, 250), (255, 255, 255), -1)
    cv2.rectangle(img, (300, 300), (450, 450), (255, 255, 255), -1)
    cv2.circle(img, (500, 150), 30, (255, 255, 255), -1)
    cv2.circle(img, (150, 500), 30, (255, 255, 255), -1)
    
    return img


def test_model(model_type: str, image: np.ndarray) -> Dict:
    try:
        logger.info(f"Testing {model_type}...")
        start = time.time()
        
        model = create_model(model_type)
        result = model.predict(image)
        
        inference_time = time.time() - start
        
        logger.info(f"{model_type}: {len(result['boxes'])} objects, {inference_time:.3f}s")
        
        return {
            'model': model_type,
            'detections': len(result['boxes']),
            'inference_time': inference_time,
            'boxes': result['boxes'][:5] if result['boxes'] else []
        }
    
    except Exception as e:
        logger.error(f"{model_type}: {e}")
        return {
            'model': model_type,
            'error': str(e)
        }


def run_experiments():
    logger.info("=" * 60)
    logger.info("Running Experiments")
    logger.info("=" * 60)
    
    test_image = create_test_image()
    
    models = get_available_models()
    logger.info(f"Testing {len(models)} models: {models}")
    
    results = []
    for model_type in models:
        result = test_model(model_type, test_image)
        results.append(result)
    
    output_dir = Path('outputs/experiments')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    json_path = output_dir / f'experiment_results_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    md_path = output_dir / f'experiment_results_{timestamp}.md'
    with open(md_path, 'w') as f:
        f.write("# Experiment Results\n\n")
        f.write(f"**Timestamp:** {datetime.now().isoformat()}\n\n")
        f.write("| Model | Detections | Time (s) |\n")
        f.write("|-------|------------|----------|\n")
        for r in results:
            if 'error' in r:
                f.write(f"| {r['model']} | Failed | - |\n")
            else:
                f.write(f"| {r['model']} | {r['detections']} | {r['inference_time']:.3f} |\n")
    
    logger.info("=" * 60)
    logger.info("Results Summary")
    logger.info("=" * 60)
    
    successful = [r for r in results if 'error' not in r]
    failed = [r for r in results if 'error' in r]
    
    logger.info(f"Successful: {len(successful)} models")
    logger.info(f"Failed: {len(failed)} models")
    
    if successful:
        times = [r['inference_time'] for r in successful]
        detections = [r['detections'] for r in successful]
        fastest = min(times)
        most_detections = max(detections)
        
        logger.info(f"Fastest: {successful[times.index(fastest)]['model']} ({fastest:.3f}s)")
        logger.info(f"Most objects: {successful[detections.index(most_detections)]['model']} ({most_detections})")
    
    logger.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    run_experiments()