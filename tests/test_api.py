from fastapi.testclient import TestClient
from app.api import app
import json

def test_predict_tabular_service_unavailable():
    # If model absent, should return 503 or 200 if model present
    with TestClient(app) as client:
        resp = client.post('/predict_tabular', json={'data': {}})
    assert resp.status_code in (200, 503)


def test_predict_image_service_unavailable():
    files = {'file': ('test.jpg', b'notanimage')}
    with TestClient(app) as client:
        resp = client.post('/predict_image', files=files)
    assert resp.status_code in (200, 503, 400)
