import sqlite3
import pandas as pd
import numpy as np
import joblib
import json



class TelecomRagRetreiver:
    def __init__(self, db_path: str = "telecom_network.db", model_path: str = "telecom_xgb_model.joblib"):
        self.db_path = db_path
        self.model = joblib.load(model_path)

    def get_tower_context(self, tower_id: str) -> dict:
        connection = sqlite3.connect(self.db_path)
        meta_df = pd.read_sql("SELECT * FROM tower_metadata WHERE tower_id = ?", connection, params=(tower_id,))

        telemetry_df = pd.read_sql("""
            SELECT timestamp, traffic_volume_gb, dropped_call_rate, CPU_temperature_c 
            FROM hourly_telemetry
            WHERE tower_id = ?
            ORDER BY CPU_temperature_c DESC
            LIMIT 5
        """, connection, params=(tower_id,))
        connection.close()

        if meta_df.empty:
            return{"error": f"Tower {tower_id} not found in inventory."}
        
        top_telemetry = telemetry_df.iloc[0].to_dict()
        traffic_vol = top_telemetry['traffic_volume_gb']
        cpu_temperature = top_telemetry['CPU_temperature_c']
        temp_delta = 1.0 # Default baseline delta if instantaneous delta is unrecorded
        traffic_spike = 1.0


        thermal_flag = 1 if cpu_temperature > 82 else 0
        load_thermal_index = cpu_temperature * traffic_vol


        input_vector = np.array([[
            traffic_vol,
            cpu_temperature,
            thermal_flag,
            load_thermal_index,
            temp_delta,
            traffic_spike
        ]])


        # model prediction
        prob = float(self.model.predict_proba(input_vector)[0][1])

        if prob >= 0.09:
            status = "critical"
            action = "dispatch field engineer"

        elif prob >= 0.04:
            status = "warning"
            action = "schedule inspection"

        else:
            status = "normal"
            action = "Monitoring"


        return{
            "metadata": meta_df.to_dict(orient="records")[0],
            "top_stress_telemetry": top_telemetry, 
            "model_assessment": {
                "failure_risk": f"{prob * 100:.2f}%",
                "risk_level": status,
                "recommended_action": action
            },
            "recent_stress_history": telemetry_df.to_dict(orient="records")

        }
    
if __name__=="__main__":
    rag = TelecomRagRetreiver()
    context = rag.get_tower_context("TWR_001")
    print("Full Tower Context with FE Dispatch Decision:")
    print(json.dumps(context, indent=4))


