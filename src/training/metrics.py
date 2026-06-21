import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.optimize import linear_sum_assignment
import torch


class DetectionMetrics:
    
    def __init__(self, num_classes: int = 5, iou_thresholds: List[float] = None):
        self.num_classes = num_classes
        self.iou_thresholds = iou_thresholds or [0.5, 0.75]
    
    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def compute_ap(
        self,
        predictions: List[Dict],
        targets: List[Dict],
        iou_threshold: float = 0.5
    ) -> float:
        if not predictions or not targets:
            return 0.0
        
        sorted_preds = sorted(predictions, key=lambda x: x['confidence'], reverse=True)
        
        tp = np.zeros(len(sorted_preds))
        fp = np.zeros(len(sorted_preds))
        matched_targets = set()
        
        for i, pred in enumerate(sorted_preds):
            best_iou = 0
            best_target_idx = -1
            
            for j, target in enumerate(targets):
                if j in matched_targets:
                    continue
                
                iou = self.compute_iou(pred['bbox'], target['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_target_idx = j
            
            if best_iou >= iou_threshold and best_target_idx != -1:
                tp[i] = 1
                matched_targets.add(best_target_idx)
            else:
                fp[i] = 1
        
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / len(targets) if len(targets) > 0 else np.zeros_like(tp_cumsum)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
        
        ap = 0
        for recall_level in np.linspace(0, 1, 11):
            mask = recalls >= recall_level
            if mask.any():
                ap += np.max(precisions[mask])
        ap /= 11
        
        return ap
    
    def compute_map(
        self,
        all_predictions: List[Dict],
        all_targets: List[Dict]
    ) -> Dict:
        class_predictions = {i: [] for i in range(self.num_classes)}
        class_targets = {i: [] for i in range(self.num_classes)}
        
        for img_preds, img_targets in zip(all_predictions, all_targets):
            for pred in img_preds:
                class_predictions[pred['label']].append(pred)
            for target in img_targets:
                class_targets[target['label']].append(target)
        
        results = {}
        
        for iou_thresh in self.iou_thresholds:
            aps = []
            for class_id in range(self.num_classes):
                if len(class_targets[class_id]) == 0:
                    continue
                
                ap = self.compute_ap(
                    class_predictions[class_id],
                    class_targets[class_id],
                    iou_thresh
                )
                aps.append(ap)
            
            avg_ap = np.mean(aps) if aps else 0
            results[f'mAP@{iou_thresh}'] = avg_ap
        
        return results
    
    def compute_precision_recall_f1(
        self,
        predictions: List[Dict],
        targets: List[Dict],
        iou_threshold: float = 0.5
    ) -> Dict:
        tp = 0
        fp = 0
        matched_targets = set()
        
        for pred in predictions:
            best_iou = 0
            best_target_idx = -1
            
            for j, target in enumerate(targets):
                if j in matched_targets:
                    continue
                
                iou = self.compute_iou(pred['bbox'], target['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_target_idx = j
            
            if best_iou >= iou_threshold and best_target_idx != -1:
                tp += 1
                matched_targets.add(best_target_idx)
            else:
                fp += 1
        
        fn = len(targets) - len(matched_targets)
        
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }


class VideoMetrics:
    
    def __init__(self):
        self.fps_measurements = []
    
    def measure_fps(self, frames: int, time_seconds: float) -> float:
        fps = frames / time_seconds if time_seconds > 0 else 0
        self.fps_measurements.append(fps)
        return fps
    
    def compute_stability_score(
        self,
        predictions_sequence: List[List[Dict]]
    ) -> float:
        if len(predictions_sequence) < 2:
            return 1.0
        
        stability_scores = []
        
        for i in range(1, len(predictions_sequence)):
            prev_preds = predictions_sequence[i-1]
            curr_preds = predictions_sequence[i]
            
            if not curr_preds:
                stability_scores.append(1.0)
                continue
            
            matches = 0
            for pred in curr_preds:
                best_iou = 0
                for prev_pred in prev_preds:
                    iou = self._compute_iou(pred['bbox'], prev_pred['bbox'])
                    best_iou = max(best_iou, iou)
                
                if best_iou >= 0.5:
                    matches += 1
            
            stability = matches / len(curr_preds) if curr_preds else 1.0
            stability_scores.append(stability)
        
        return np.mean(stability_scores) if stability_scores else 1.0
    
    def _compute_iou(self, box1: List[float], box2: List[float]) -> float:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0