from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np


#initialize
app = FastAPI(
    title='RAN Prediction Maintenance API',
    description='Real-time RAN Cell Tower Failure Prediction Service',
    version='1.0.0'
)

#Serializing
model = joblib.load('telecom_xgb_model.joblib')
features = joblib.load('model_features.joblib')

#inputing pydantic definition
class TelemetryPayload(BaseModel):
    tower_id: str
    traffic_volume_gb: float
    CPU_temperature_c: float
    temp_delta_1h: float = 0.0
    traffic_spike: float = 1.0

@app.get('/')
def health_check():
    return{"status": "online", "service": "RAN Failure Prediction Engine"}

@app.post('/predict')
def predict_failure(data: TelemetryPayload):
    thermal_flag = 1 if data.CPU_temperature_c >82 else 0
    load_thermal_index = data.traffic_volume_gb * data.CPU_temperature_c

    input_vector = np.array([[
        data.traffic_volume_gb,
        data.CPU_temperature_c,
        data.temp_delta_1h,
        data.traffic_spike,
        thermal_flag,
        load_thermal_index]])

    prob = float(model.predict_proba(input_vector)[0][1])

    #decision Logic
    if prob >= 0.09:
        status = 'critical'
        action = 'dispatch field engineer'
    elif prob >= 0.04:
        status = 'warning'
        action = 'schedule_inspection'
    else:
        status = 'normal'
        action = 'Monitor'

    return {
            "tower_id": data.tower_id,
            "failure_risk": f"{prob * 100:.2f}%",
            "risk_level": status,
            "recommended_action": action
        }