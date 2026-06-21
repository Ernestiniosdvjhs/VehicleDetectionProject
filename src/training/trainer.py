import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from loguru import logger
import numpy as np


class Trainer:
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        use_amp: bool = True,
        log_dir: str = 'logs',
        experiment_name: str = None
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp
        self.scaler = GradScaler() if use_amp else None
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_name = experiment_name or f"exp_{int(time.time())}"
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'val_mAP': [],
            'learning_rates': []
        }
        self.best_mAP = 0.0
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict:
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
        
        for batch in pbar:
            images = batch['images'].to(self.device)
            targets = self._prepare_targets(batch)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    loss_dict = self.model(images, targets)
                    loss = sum(loss for loss in loss_dict.values())
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss_dict = self.model(images, targets)
                loss = sum(loss for loss in loss_dict.values())
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
        
        avg_loss = total_loss / num_batches
        
        if self.scheduler:
            self.scheduler.step()
        
        return {'loss': avg_loss}
    
    def validate(self, dataloader: DataLoader) -> Dict:
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                images = batch['images'].to(self.device)
                targets = self._prepare_targets(batch)
                
                if self.use_amp:
                    with autocast():
                        loss_dict = self.model(images, targets)
                        loss = sum(loss for loss in loss_dict.values())
                else:
                    loss_dict = self.model(images, targets)
                    loss = sum(loss for loss in loss_dict.values())
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        return {'loss': avg_loss}
    
    def _prepare_targets(self, batch: Dict) -> List[Dict]:
        targets = []
        for i in range(len(batch['images'])):
            target = {
                'boxes': batch['boxes'][i].to(self.device),
                'labels': batch['labels'][i].to(self.device),
                'image_id': torch.tensor([i]).to(self.device),
                'area': (batch['boxes'][i][:, 2] - batch['boxes'][i][:, 0]) * \
                       (batch['boxes'][i][:, 3] - batch['boxes'][i][:, 1]),
                'iscrowd': torch.zeros(len(batch['boxes'][i])).to(self.device)
            }
            targets.append(target)
        return targets
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        save_dir: str = 'checkpoints',
        early_stopping_patience: int = 10
    ) -> Dict:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        best_mAP = 0.0
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            logger.info(f"Epoch {epoch}/{num_epochs}")
            start_time = time.time()
            
            train_metrics = self.train_epoch(train_loader, epoch)
            
            val_metrics = self.validate(val_loader)
            
            epoch_time = time.time() - start_time
            
            self.metrics['train_loss'].append(train_metrics['loss'])
            self.metrics['val_loss'].append(val_metrics['loss'])
            self.metrics['learning_rates'].append(
                self.optimizer.param_groups[0]['lr']
            )
            
            logger.info(
                f"Epoch {epoch}: Train Loss: {train_metrics['loss']:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"Time: {epoch_time:.2f}s"
            )
            
            current_mAP = val_metrics.get('mAP', 0)
            if current_mAP > best_mAP:
                best_mAP = current_mAP
                patience_counter = 0
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'metrics': val_metrics,
                    'best_mAP': best_mAP
                }
                torch.save(checkpoint, save_dir / f'best_model_epoch_{epoch}.pth')
                logger.info(f"New best model saved! mAP: {best_mAP:.4f}")
            else:
                patience_counter += 1
            
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch} epochs")
                break
            
            with open(save_dir / 'metrics.json', 'w') as f:
                json.dump(self.metrics, f, indent=2)
        
        return {
            'best_mAP': best_mAP,
            'final_metrics': self.metrics,
            'best_epoch': epoch - patience_counter
        }