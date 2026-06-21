import json
import shutil
from pathlib import Path
import random

def prepare_small_dataset(
    coco_ann_file: str = "data/annotations/instances_train2017.json",
    coco_img_dir: str = "data/images/train2017",
    output_dir: str = "data/vehicles_small",
    num_images: int = 500,
    vehicle_classes: list = [2, 3, 5, 7]
):
    print("Preparing small dataset...")
    
    with open(coco_ann_file, 'r') as f:
        data = json.load(f)
    
    filtered_anns = []
    for ann in data['annotations']:
        if ann['category_id'] in vehicle_classes:
            filtered_anns.append(ann)
    
    img_ids = list(set(ann['image_id'] for ann in filtered_anns))
    random.shuffle(img_ids)
    selected_ids = img_ids[:num_images]
    
    final_anns = [ann for ann in filtered_anns if ann['image_id'] in selected_ids]
    final_imgs = [img for img in data['images'] if img['id'] in selected_ids]
    
    class_mapping = {2: 4, 3: 0, 5: 1, 7: 2}
    class_names = ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle']
    
    categories = []
    for cid in vehicle_classes:
        categories.append({
            'id': class_mapping.get(cid, cid),
            'name': class_names[class_mapping.get(cid, 0)],
            'supercategory': 'vehicle'
        })
    
    for ann in final_anns:
        ann['category_id'] = class_mapping.get(ann['category_id'], 0)
    
    output_path = Path(output_dir)
    for split in ['train', 'val']:
        (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_path / split / 'annotations').mkdir(parents=True, exist_ok=True)
    
    print(f"Copying {len(final_imgs)} images...")
    for img in final_imgs:
        src = Path(coco_img_dir) / img['file_name']
        dst = output_path / 'train' / 'images' / img['file_name']
        if src.exists():
            shutil.copy2(src, dst)
    
    split_data = {
        'info': data.get('info', {}),
        'licenses': data.get('licenses', []),
        'categories': categories,
        'images': final_imgs,
        'annotations': final_anns
    }
    
    with open(output_path / 'train' / 'annotations' / 'annotations.json', 'w') as f:
        json.dump(split_data, f, indent=2)
    
    print(f"Dataset created at {output_path}")
    print(f"   Images: {len(final_imgs)}")
    print(f"   Annotations: {len(final_anns)}")

if __name__ == "__main__":
    prepare_small_dataset()