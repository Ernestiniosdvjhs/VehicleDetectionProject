import logging
import sys
from pathlib import Path
from datetime import datetime
from loguru import logger


def setup_logger(
    name: str = "vehicle_detection",
    log_file: str = None,
    level: str = "INFO"
):
    logger.remove()
    
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
        level=level,
        colorize=True
    )
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_path,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} - {message}",
            level=level,
            rotation="100 MB",
            retention="30 days",
            compression="zip"
        )
    
    return logger


def get_logger(name: str = "vehicle_detection"):
    return logger.bind(name=name)


class Logger:
    
    def __init__(self, name: str = "vehicle_detection", log_dir: str = "logs"):
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = setup_logger(
            name=name,
            log_file=self.log_dir / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
        )
    
    def info(self, message: str):
        self.logger.info(message)
    
    def debug(self, message: str):
        self.logger.debug(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)
    
    def success(self, message: str):
        self.logger.success(message)
    
    def critical(self, message: str):
        self.logger.critical(message)