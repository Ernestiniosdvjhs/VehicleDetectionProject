import pytest
import requests
import cv2
import numpy as np
import time

BASE_URL = "http://localhost:8000"


@pytest.fixture
def test_image():
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), -1)
    cv2.rectangle(img, (350, 350), (550, 550), (255, 255, 255), -1)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


def test_health():
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()['status'] == 'healthy'


def test_predict(test_image):
    files = {'file': ('test.jpg', test_image, 'image/jpeg')}
    response = requests.post(f"{BASE_URL}/predict", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data['success'] is True
    assert 'detections' in data
    assert 'num_objects' in data


def test_predict_with_params(test_image):
    files = {'file': ('test.jpg', test_image, 'image/jpeg')}
    response = requests.post(
        f"{BASE_URL}/predict",
        files=files,
        params={'model_type': 'yolo', 'conf_thresh': 0.5}
    )
    assert response.status_code == 200
    data = response.json()
    assert data['success'] is True


def test_predict_invalid_model(test_image):
    files = {'file': ('test.jpg', test_image, 'image/jpeg')}
    response = requests.post(
        f"{BASE_URL}/predict",
        files=files,
        params={'model_type': 'invalid_model'}
    )
    # Should return 200 with error or 500
    assert response.status_code in [200, 500]


def test_predict_invalid_file():
    files = {'file': ('test.txt', b'invalid', 'text/plain')}
    response = requests.post(f"{BASE_URL}/predict", files=files)
    assert response.status_code in [400, 500, 200]


def test_stats():
    response = requests.get(f"{BASE_URL}/stats")
    assert response.status_code == 200
    data = response.json()
    assert 'total_detections' in data
    assert 'by_model' in data


def test_history():
    response = requests.get(f"{BASE_URL}/history")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_models():
    response = requests.get(f"{BASE_URL}/models")
    assert response.status_code == 200
    data = response.json()
    assert 'available_models' in data
    assert 'model_info' in data


def test_performance():
    response = requests.get(f"{BASE_URL}/performance")
    assert response.status_code == 200


def test_concurrent(test_image):
    import concurrent.futures
    
    def make_request():
        files = {'file': ('test.jpg', test_image, 'image/jpeg')}
        try:
            response = requests.post(f"{BASE_URL}/predict", files=files, timeout=30)
            return response.status_code == 200
        except:
            return False
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(make_request) for _ in range(10)]
        results = [f.result() for f in futures]
    
    assert all(results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])