import numpy as np
from typing import List, Dict, Tuple


class PostProcessor:
    
    CLASSES = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    
    def __init__(
        self,
        nms_thresh: float = 0.45,
        min_confidence: float = 0.25,
        min_area: int = 100
    ):
        self.nms_thresh = nms_thresh
        self.min_confidence = min_confidence
        self.min_area = min_area
    
    def process(
        self,
        boxes: List[List[float]],
        scores: List[float],
        labels: List[int]
    ) -> List[Dict]:
        if not boxes:
            return []
        
        boxes = np.array(boxes)
        scores = np.array(scores)
        labels = np.array(labels)
        
        mask = scores >= self.min_confidence
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]
        
        if len(boxes) == 0:
            return []
        
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        mask = areas >= self.min_area
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]
        
        if len(boxes) == 0:
            return []
        
        keep = self._nms(boxes, scores, self.nms_thresh)
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
        
        detections = []
        for box, score, label in zip(boxes, scores, labels):
            detections.append({
                'bbox': box.tolist(),
                'confidence': float(score),
                'class_id': int(label),
                'class_name': self.CLASSES[int(label)] if int(label) < len(self.CLASSES) else 'Unknown'
            })
        
        return detections
    
    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
        if len(boxes) == 0:
            return np.array([])
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return np.array(keep)