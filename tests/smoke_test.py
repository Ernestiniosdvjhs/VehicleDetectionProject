import requests
import time
import json
from pathlib import Path

BASE_URL = "http://localhost:8000"

def test_health():
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        assert response.status_code == 200
        data = response.json()
        assert data['status'] in ['healthy', 'degraded']
        print("Health check passed")
        return True
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_stats():
    try:
        response = requests.get(f"{BASE_URL}/stats", timeout=5)
        assert response.status_code == 200
        data = response.json()
        assert 'total_detections' in data
        print("Stats endpoint passed")
        return True
    except Exception as e:
        print(f"Stats failed: {e}")
        return False

def test_models():
    try:
        response = requests.get(f"{BASE_URL}/models", timeout=5)
        assert response.status_code == 200
        data = response.json()
        assert 'models' in data
        print("Models endpoint passed")
        return True
    except Exception as e:
        print(f"Models failed: {e}")
        return False

def test_predict():
    try:
        import cv2
        import numpy as np
        
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.rectangle(img, (100, 100), (200, 200), (255, 255, 255), -1)
        cv2.imwrite('test.jpg', img)
        
        with open('test.jpg', 'rb') as f:
            files = {'file': ('test.jpg', f, 'image/jpeg')}
            response = requests.post(
                f"{BASE_URL}/predict",
                files=files,
                params={'conf_thresh': 0.25},
                timeout=30
            )
        
        if response.status_code == 200:
            data = response.json()
            print(f"Predict passed: {data.get('num_objects', 0)} objects")
            return True
        else:
            print(f"Predict failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"Predict failed: {e}")
        return False

def run_smoke_tests():
    print("=" * 60)
    print("Running Smoke Tests")
    print("=" * 60)
    
    tests = [
        ("Health", test_health),
        ("Stats", test_stats),
        ("Models", test_models),
        ("Predict", test_predict)
    ]
    
    passed = 0
    total = len(tests)
    
    for name, test_func in tests:
        print(f"\nTesting {name}...")
        if test_func():
            passed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("All tests passed!")
    else:
        print("Some tests failed")
    
    return passed == total

if __name__ == "__main__":
    run_smoke_tests()