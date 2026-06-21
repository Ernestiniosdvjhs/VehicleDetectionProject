import os
import json
import requests
from tqdm import tqdm
from pathlib import Path
import zipfile
import shutil
from typing import Dict, List, Optional


class COCODataDownloader:
    
    def __init__(
        self,
        data_dir: str = 'data',
        year: str = '2017'
    ):
        self.data_dir = Path(data_dir)
        self.year = year
        self.base_url = f'http://images.cocodataset.org'
        self.annotations_url = f'{self.base_url}/annotations'
        self.images_url = f'{self.base_url}/zips'
        
        self.ann_files = {
            'train': f'annotations_trainval{year}.zip',
            'val': f'annotations_trainval{year}.zip'
        }
        
        self.image_files = {
            'train': f'train{year}.zip',
            'val': f'val{year}.zip',
            'test': f'test{year}.zip'
        }
        
        self.vehicle_classes = [1, 2, 3, 4, 5, 6, 7, 8]
    
    def download_file(self, url: str, dest_path: Path) -> None:
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=dest_path.name) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    f.write(data)
                    pbar.update(len(data))
    
    def extract_zip(self, zip_path: Path, extract_dir: Path) -> None:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        zip_path.unlink()
    
    def download_dataset(self) -> None:
        print("Downloading COCO dataset...")
        
        annotations_dir = self.data_dir / 'annotations'
        images_dir = self.data_dir / 'images'
        annotations_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)
        
        for split, file in self.ann_files.items():
            url = f'{self.annotations_url}/{file}'
            dest = annotations_dir / file
            
            if not dest.exists():
                print(f"Downloading {file}...")
                self.download_file(url, dest)
                self.extract_zip(dest, annotations_dir)
            else:
                print(f"{file} already exists")
        
        for split, file in self.image_files.items():
            url = f'{self.images_url}/{file}'
            dest = images_dir / file
            
            if not dest.exists():
                print(f"Downloading {file}...")
                self.download_file(url, dest)
                self.extract_zip(dest, images_dir)
            else:
                print(f"{file} already exists")
        
        print("Dataset download complete!")
    
    def filter_vehicle_annotations(self) -> None:
        print("Filtering annotations for vehicle classes...")
        
        ann_dir = self.data_dir / 'annotations'
        
        for split in ['train', 'val']:
            ann_file = ann_dir / f'instances_{split}{self.year}.json'
            
            if not ann_file.exists():
                print(f"{ann_file} not found")
                continue
            
            with open(ann_file, 'r') as f:
                data = json.load(f)
            
            filtered_categories = [
                cat for cat in data['categories']
                if cat['id'] in self.vehicle_classes
            ]
            
            filtered_annotations = [
                ann for ann in data['annotations']
                if ann['category_id'] in self.vehicle_classes
            ]
            
            image_ids = set(ann['image_id'] for ann in filtered_annotations)
            filtered_images = [
                img for img in data['images']
                if img['id'] in image_ids
            ]
            
            filtered_data = {
                'info': data.get('info', {}),
                'licenses': data.get('licenses', []),
                'categories': filtered_categories,
                'images': filtered_images,
                'annotations': filtered_annotations
            }
            
            output_file = ann_dir / f'vehicle_instances_{split}{self.year}.json'
            with open(output_file, 'w') as f:
                json.dump(filtered_data, f, indent=2)
            
            print(f"Filtered {split} split: {len(filtered_images)} images, {len(filtered_annotations)} annotations")
    
    def prepare_dataset(self) -> None:
        print("Preparing dataset...")
        
        splits_dir = self.data_dir / 'splits'
        splits_dir.mkdir(parents=True, exist_ok=True)
        
        ann_dir = self.data_dir / 'annotations'
        
        for split in ['train', 'val']:
            source_file = ann_dir / f'vehicle_instances_{split}{self.year}.json'
            if source_file.exists():
                dest_file = splits_dir / f'{split}.json'
                shutil.copy(source_file, dest_file)
                print(f"Copied {split} split to {dest_file}")
        
        print("Dataset preparation complete!")


def main():
    downloader = COCODataDownloader()
    
    downloader.download_dataset()
    
    downloader.filter_vehicle_annotations()
    
    downloader.prepare_dataset()
    
    print("Dataset ready for training!")


if __name__ == "__main__":
    main()