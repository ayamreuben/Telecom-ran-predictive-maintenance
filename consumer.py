import json
import logging
import os
import time
import joblib
import numpy as np
import pandas as pd
import pika

# Environment Configuration
RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "rabbitmq")
QUEUE_NAME = os.getenv("QUEUE_NAME", "ran_telemetry_queue")
MODEL_PATH = os.getenv("MODEL_PATH", "telecom_xgb_model.joblib")

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# Load Model
logging.info(f"[Consumer Init] Loading trained model from '{MODEL_PATH}'...")
try:
    model = joblib.load(MODEL_PATH)
    logging.info("[Consumer Init] Model loaded successfully.")
except Exception as e:
    logging.warning(f"Could not load '{MODEL_PATH}': {e}")
    logging.warning("Running in fallback heuristic mode for demonstration.")
    model = None


def preprocessing_telemetry(data: dict) -> pd.DataFrame:
    """
    Preprocesses raw incoming telemetry dictionary into the exact 6 features
    expected by the trained XGBoost model.
    """
    equipment_temp = float(data.get("equipment_temp_c") or 0.0)
    prb_usage = float(data.get("prb_usage_pct") or 0.0)
    
    # Map raw fields / synthetic proxies to match the trained model's feature set
    feature_dict = {
        "traffic_volume_gb": float(data.get("traffic_volume_gb") or (prb_usage * 1.5)),
        "CPU_temperature_c": float(data.get("CPU_temperature_c") or equipment_temp),
        "thermal_distress_flag": float(
            data.get("thermal_distress_flag") or (1.0 if equipment_temp > 75.0 else 0.0)
        ),
        "load_thermal_index": float(
            data.get("load_thermal_index") or ((prb_usage / 100.0) * equipment_temp)
        ),
        "temp_delta_1h": float(data.get("temp_delta_1h") or 0.0),
        "traffic_spike": float(
            data.get("traffic_spike") or (1.0 if prb_usage > 85.0 else 0.0)
        )
    }

    # Enforce exact column ordering expected by the model
    columns = [
        "traffic_volume_gb",
        "CPU_temperature_c",
        "thermal_distress_flag",
        "load_thermal_index",
        "temp_delta_1h",
        "traffic_spike"
    ]
    
    return pd.DataFrame([feature_dict])[columns]


def predict_failure_risk(data: dict) -> float:
    """Calculates risk percentage using XGBoost model or heuristic fallback."""
    try:
        if model is not None:
            df_feature = preprocessing_telemetry(data)
            probabilities = model.predict_proba(df_feature)
            return float(probabilities[0][1])
        else:
            # Heuristic estimation if no model artifact is present
            prb = float(data.get("prb_usage_pct") or 0.0)
            ho_fail = float(data.get("handover_failure_rate") or 0.0)
            temp = float(data.get("equipment_temp_c") or 0.0)

            stress_score = (
                (prb / 100.0) * 0.3
                + ho_fail * 0.3
                + (temp / 100.0) * 0.4
            )
            return round(min(1.0, max(0.0, stress_score)), 4)

    except Exception as e:
        logging.error(f"Error during prediction calculation: {e}")
        return 0.0


def process_telemetry_message(ch, method, properties, body):
    """Callback triggered on incoming RabbitMQ payload."""
    try:
        data = json.loads(body.decode("utf-8"))
        tower_id = data.get("tower_id", "UNKNOWN_TOWER")

        failure_probability = predict_failure_risk(data)

        equipment_temp = data.get("equipment_temp_c", 0.0)
        call_drop_rate = data.get("call_drop_rate", 0.0)
        prb_usage = data.get("prb_usage_pct", 0.0)

        if failure_probability >= 0.75:
            print(
                f"🚨 [HIGH RISK ALERT] {tower_id} | Risk: {failure_probability * 100:.1f}% | "
                f"Temp: {equipment_temp}°C | Call Drops: {call_drop_rate * 100:.2f}% | "
                f"PRB: {prb_usage}% -> Dispatching Ticket!"
            )
        else:
            print(f"🟢 [Normal] {tower_id} | Risk: {failure_probability * 100:.1f}%")

        ch.basic_ack(delivery_tag=method.delivery_tag)

    except Exception as e:
        logging.error(f"Error processing telemetry message: {e}")
        # Reject message without requeue to prevent poisoning loop on unparseable JSON
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)


def start_consumer():
    credentials = pika.PlainCredentials("guest", "guest")
    parameters = pika.ConnectionParameters(
        host=RABBITMQ_HOST,
        port=5672,
        credentials=credentials,
        heartbeat=600,
        blocked_connection_timeout=300,
    )

    connection = None
    max_retries = 10
    retry_delay = 5

    for attempt in range(1, max_retries + 1):
        try:
            logging.info(
                f"[Consumer Init] Connecting to RabbitMQ at '{RABBITMQ_HOST}' (attempt {attempt}/{max_retries})..."
            )
            connection = pika.BlockingConnection(parameters)
            logging.info("Connected to RabbitMQ successfully!")
            break
        except pika.exceptions.AMQPConnectionError as e:
            if attempt == max_retries:
                logging.error("Could not connect to RabbitMQ. Exiting.")
                raise e
            logging.warning(f"RabbitMQ not ready yet ({e}). Retrying in {retry_delay}s...")
            time.sleep(retry_delay)

    channel = connection.channel()
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    channel.basic_qos(prefetch_count=10)

    channel.basic_consume(
        queue=QUEUE_NAME,
        on_message_callback=process_telemetry_message
    )

    logging.info(f'[Consumer Running] Listening for live telemetry on "{QUEUE_NAME}"...')

    try:
        channel.start_consuming()
    except KeyboardInterrupt:
        logging.info("[Consumer Stopping] Closing connection...")
        channel.stop_consuming()
        if connection and not connection.is_closed:
            connection.close()


if __name__ == "__main__":
    try:
        start_consumer()
    except KeyboardInterrupt:
        logging.info("Consumer stopped by user.")