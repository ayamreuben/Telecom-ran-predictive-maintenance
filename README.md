# Telecom RAN Predictive Maintenance Engine

An end-to-end machine learning system and REST microservice for real-time Radio Access Network (RAN) cell tower hardware failure prediction and automated operational dispatching.

## System Architecture

[ Telemetry Stream ] --> [ Temporal Feature Engineering ] --> [ XGBoost Classifier ] --> [ FastAPI REST API ] --> [ Field Dispatch ]

## Features & Highlights

- **Dynamic Temporal Signal Engineering**: Captures rapid thermal acceleration ($\Delta T$ 1-hour slope) and traffic surges relative to rolling baselines rather than relying on static spatial coordinates.
- **Cost-Weighted Threshold Tuning**: Optimized $P \ge 0.09$ probability threshold to prioritize recall and mitigate high-cost network outage events.
- **Microservice Containerization**: Standardized Docker environment serving low-latency REST inferences via FastAPI and Uvicorn with Pydantic payload validation.

## API Specification

### 1. Health Check

Checks if the microservice is up and running cleanly.

- **Endpoint:** `GET /`
- **Response:** `{"status": "healthy", "service": "RAN Predictive Maintenance API"}`

---

### 2. Predict Cell Tower Failure

Evaluates operational telemetry vectors and returns failure probabilities and dispatch actions.

- **Endpoint:** `POST /predict`
- **Header:** `Content-Type: application/json`

#### Sample Request Body:

```json
{
  "tower_id": "ACC_TOWER_088",
  "traffic_volume_gb": 85.0,
  "CPU_temperature_c": 89.4,
  "temp_delta_1h": 12.5,
  "traffic_spike": 2.40
}

{
  "tower_id": "ACC_TOWER_088",
  "failure_risk": "94.85%",
  "risk_level": "CRITICAL",
  "recommended_action": "DISPATCH_FIELD_ENGINEER"
}
```
