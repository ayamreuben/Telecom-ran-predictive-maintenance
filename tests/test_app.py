from fastapi.testclient import TestClient
from app import app

Client = TestClient(app)

def test_health_check():
    response = Client.get("/")
    assert response.status_code == 200
    assert response.json()== {"status": "online", "service": "RAN Failure Prediction Engine"}
    

def test_predict_endpoint_normal():
    payload = {
        "tower_id": "TOWER-001",
        "traffic_volume_gb": 45.5,
        "CPU_temperature_c": 65.0,
        "temp_delta_1h": 1.2,
        "traffic_spike": 1.0
    }

    response = Client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["tower_id"] == "TOWER-001"
    assert "failure_risk" in data
    assert data["risk_level"] in ["normal", "warning", "critical"]
    assert "recommended_action" in data
