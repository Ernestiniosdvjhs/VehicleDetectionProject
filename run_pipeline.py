import os
import sys
import time
import subprocess
import threading
import webbrowser
from pathlib import Path
from loguru import logger

logger.add("logs/pipeline.log", rotation="100 MB", level="INFO")

class PipelineRunner:
    
    def __init__(self):
        self.base_dir = Path.cwd()
        self.services = {}
        self.running = True
    
    def check_environment(self):
        logger.info("Checking environment...")
        
        import sys
        logger.info(f"Python: {sys.version}")
        
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            else:
                logger.warning("GPU not available, using CPU")
        except:
            logger.warning("PyTorch not available")
        
        if (self.base_dir / "data" / "splits" / "train.json").exists():
            logger.info("Data found")
        else:
            logger.warning("Data not found, some features may not work")
        
        return True
    
    def start_api(self):
        logger.info("Starting API service...")
        
        def run():
            os.chdir(self.base_dir)
            cmd = [sys.executable, "service/app.py"]
            
            try:
                subprocess.run(cmd, check=True)
            except Exception as e:
                logger.error(f"API error: {e}")
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        
        self.services['api'] = {
            'thread': thread,
            'url': 'http://localhost:8000',
            'docs': 'http://localhost:8000/docs'
        }
        
        time.sleep(5)
        logger.info("API running at http://localhost:8000")
        logger.info("Docs at http://localhost:8000/docs")
    
    def start_ui(self):
        logger.info("Starting Streamlit UI...")
        
        def run():
            os.chdir(self.base_dir)
            cmd = [
                sys.executable, "-m", "streamlit",
                "run", "service/streamlit_app.py",
                "--server.port", "8501",
                "--server.address", "0.0.0.0"
            ]
            
            try:
                subprocess.run(cmd, check=True)
            except Exception as e:
                logger.error(f"UI error: {e}")
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        
        self.services['ui'] = {
            'thread': thread,
            'url': 'http://localhost:8501'
        }
        
        time.sleep(5)
        logger.info("UI running at http://localhost:8501")
    
    def start_mlflow(self):
        logger.info("Starting MLflow...")
        
        def run():
            os.chdir(self.base_dir)
            cmd = [
                sys.executable, "-m", "mlflow",
                "ui",
                "--host", "0.0.0.0",
                "--port", "5000"
            ]
            
            try:
                subprocess.run(cmd, check=True)
            except Exception as e:
                logger.error(f"MLflow error: {e}")
        
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        
        self.services['mlflow'] = {
            'thread': thread,
            'url': 'http://localhost:5000'
        }
        
        time.sleep(3)
        logger.info("MLflow running at http://localhost:5000")
    
    def run_tests(self):
        logger.info("Running smoke tests...")
        
        try:
            import requests
            time.sleep(3)
            
            try:
                response = requests.get("http://localhost:8000/health", timeout=5)
                if response.status_code == 200:
                    logger.info("Health check passed")
                else:
                    logger.error(f"Health check failed: {response.status_code}")
            except Exception as e:
                logger.error(f"Health check failed: {e}")
            
            try:
                response = requests.get("http://localhost:8000/stats", timeout=5)
                if response.status_code == 200:
                    logger.info("Stats endpoint working")
                else:
                    logger.error(f"Stats failed: {response.status_code}")
            except Exception as e:
                logger.error(f"Stats failed: {e}")
                
        except ImportError:
            logger.warning("requests not installed, skipping tests")
    
    def open_browsers(self):
        logger.info("Opening browsers...")
        
        urls = [
            ("API", "http://localhost:8000"),
            ("Docs", "http://localhost:8000/docs"),
            ("UI", "http://localhost:8501")
        ]
        
        for name, url in urls:
            try:
                webbrowser.open(url)
                logger.info(f"Opened {name}: {url}")
                time.sleep(1)
            except Exception as e:
                logger.error(f"Cannot open {name}: {e}")
    
    def run(self):
        logger.info("=" * 60)
        logger.info("Vehicle Detection - Full Pipeline")
        logger.info("=" * 60)
        
        if not self.check_environment():
            logger.error("Environment check failed!")
            return
        
        self.start_api()
        self.start_ui()
        self.start_mlflow()
        
        self.run_tests()
        
        self.open_browsers()
        
        logger.info("=" * 60)
        logger.info("All services are running!")
        logger.info("API: http://localhost:8000")
        logger.info("Docs: http://localhost:8000/docs")
        logger.info("UI: http://localhost:8501")
        logger.info("MLflow: http://localhost:5000")
        logger.info("=" * 60)
        logger.info("Press Ctrl+C to stop all services")
        
        try:
            while self.running:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\nStopping services...")
            self.running = False
            sys.exit(0)

if __name__ == "__main__":
    runner = PipelineRunner()
    runner.run()