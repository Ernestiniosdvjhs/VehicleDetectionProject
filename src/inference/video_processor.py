import cv2
import numpy as np
from typing import Dict, List, Iterator, Tuple, Optional, Callable
from pathlib import Path
import time


class VideoProcessor:
    
    def __init__(
        self,
        frame_skip: int = 2,
        target_fps: Optional[int] = None,
        target_size: Optional[Tuple[int, int]] = None
    ):
        self.frame_skip = frame_skip
        self.target_fps = target_fps or 30
        self.target_size = target_size
    
    def process_video(
        self,
        video_path: str,
        callback: Callable,
        output_path: Optional[str] = None,
        show_progress: bool = True
    ) -> Dict:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if self.target_size:
            width, height = self.target_size
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, self.target_fps, (width, height))
        
        frame_count = 0
        processed_count = 0
        results = []
        
        if show_progress:
            from tqdm import tqdm
            pbar = tqdm(total=total_frames, desc="Processing video")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % self.frame_skip == 0:
                if self.target_size:
                    frame = cv2.resize(frame, self.target_size)
                
                result = callback(frame, frame_count)
                results.append(result)
                processed_count += 1
                
                if writer and 'annotated' in result:
                    writer.write(result['annotated'])
            else:
                if writer:
                    if self.target_size:
                        frame = cv2.resize(frame, self.target_size)
                    writer.write(frame)
            
            frame_count += 1
            if show_progress:
                pbar.update(1)
        
        if show_progress:
            pbar.close()
        
        cap.release()
        if writer:
            writer.release()
        
        return {
            'total_frames': frame_count,
            'processed_frames': processed_count,
            'fps': fps,
            'results': results
        }
    
    def stream_frames(self, video_path: str) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if self.target_size:
                frame = cv2.resize(frame, self.target_size)
            
            yield frame
        
        cap.release()
    
    def get_video_info(self, video_path: str) -> Dict:
        cap = cv2.VideoCapture(video_path)
        
        info = {
            'fps': int(cap.get(cv2.CAP_PROP_FPS)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / int(cap.get(cv2.CAP_PROP_FPS))
        }
        
        cap.release()
        return info
    
    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        interval: int = 30,
        max_frames: Optional[int] = None
    ) -> List[str]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        saved_count = 0
        saved_paths = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % interval == 0:
                if max_frames and saved_count >= max_frames:
                    break
                
                path = output_dir / f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(str(path), frame)
                saved_paths.append(str(path))
                saved_count += 1
            
            frame_count += 1
        
        cap.release()
        return saved_paths