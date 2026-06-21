import time
import numpy as np
from typing import Dict, List, Optional, Union
from pathlib import Path
import cv2

from src.models.model_factory import create_model
from src.inference.postprocess import PostProcessor


class Predictor:
    
    def __init__(
        self,
        model_type: str = 'yolo',
        conf_thresh: float = 0.25,
        nms_thresh: float = 0.45,
        device: str = 'cuda',
        **kwargs
    ):
        self.model_type = model_type
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.device = device
        
        self.model = create_model(
            model_type,
            device=device,
            conf_thresh=conf_thresh,
            **kwargs
        )
        
        self.postprocessor = PostProcessor(
            nms_thresh=nms_thresh,
            min_confidence=conf_thresh
        )
        
        self.inference_times = []
        self.total_predictions = 0
    
    def predict(self, image: np.ndarray) -> Dict:
        start_time = time.time()
        
        raw_predictions = self.model.predict(image)
        
        detections = self.postprocessor.process(
            raw_predictions['boxes'],
            raw_predictions['scores'],
            raw_predictions['labels']
        )
        
        inference_time = time.time() - start_time
        self.inference_times.append(inference_time)
        self.total_predictions += 1
        
        return {
            'detections': detections,
            'num_objects': len(detections),
            'inference_time': inference_time,
            'model_type': self.model_type
        }
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Dict]:
        results = []
        for image in images:
            results.append(self.predict(image))
        return results
    
    def predict_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        skip_frames: int = 2,
        display: bool = False
    ) -> Dict:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        processed_count = 0
        total_detections = 0
        all_detections = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % skip_frames == 0:
                result = self.predict(frame)
                detections = result['detections']
                
                total_detections += len(detections)
                all_detections.append(detections)
                processed_count += 1
                
                annotated = self._draw_detections(frame, detections)
                if display:
                    cv2.imshow('Detection', annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                if writer:
                    writer.write(annotated)
            else:
                if writer:
                    writer.write(frame)
            
            frame_count += 1
        
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        return {
            'total_frames': frame_count,
            'processed_frames': processed_count,
            'total_detections': total_detections,
            'avg_detections_per_frame': total_detections / processed_count if processed_count > 0 else 0,
            'fps': fps,
            'video_info': {
                'width': width,
                'height': height,
                'duration': frame_count / fps
            },
            'all_detections': all_detections
        }
    
    def _draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        from src.utils.visualization import draw_boxes
        return draw_boxes(image, detections)
    
    def get_performance_stats(self) -> Dict:
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            'avg_time_ms': np.mean(times) * 1000,
            'std_time_ms': np.std(times) * 1000,
            'min_time_ms': np.min(times) * 1000,
            'max_time_ms': np.max(times) * 1000,
            'fps': 1.0 / np.mean(times),
            'total_predictions': self.total_predictions
        }
    
    def reset_stats(self):
        self.inference_times = []
        self.total_predictions = 0