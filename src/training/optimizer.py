import torch
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from typing import Dict, Optional


def get_optimizer(
    model: torch.nn.Module,
    optimizer_type: str = 'SGD',
    learning_rate: float = 0.01,
    weight_decay: float = 0.0005,
    momentum: float = 0.9,
    **kwargs
) -> torch.optim.Optimizer:
    
    optimizer_map = {
        'SGD': lambda: SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        ),
        'Adam': lambda: Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        ),
        'AdamW': lambda: AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    }
    
    if optimizer_type not in optimizer_map:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    return optimizer_map[optimizer_type]()


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = 'cosine',
    num_epochs: int = 50,
    **kwargs
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    
    scheduler_map = {
        'cosine': lambda: CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=1e-7
        ),
        'step': lambda: StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 30),
            gamma=kwargs.get('gamma', 0.1)
        ),
        'reduce_on_plateau': lambda: ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True
        )
    }
    
    if scheduler_type not in scheduler_map:
        return None
    
    return scheduler_map[scheduler_type]()