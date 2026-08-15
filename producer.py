import json
import logging
import os
import random
import time
import pika

# Environment Configuration
RABBITMQ_HOST = os.getenv("RABBITMQ_HOST", "rabbitmq")
QUEUE_NAME = os.getenv("QUEUE_NAME", "ran_telemetry_queue")

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


def connect_rabbitmq(max_retries: int = 10, retry_delay: int = 5):
    """Establishes connection to RabbitMQ with retry logic on startup."""
    credentials = pika.PlainCredentials("guest", "guest")
    parameters = pika.ConnectionParameters(
        host=RABBITMQ_HOST,
        port=5672,
        credentials=credentials,
        heartbeat=600,
        blocked_connection_timeout=300,
    )

    for attempt in range(1, max_retries + 1):
        try:
            logging.info(
                f"[Producer Init] Connecting to RabbitMQ at '{RABBITMQ_HOST}' (attempt {attempt}/{max_retries})..."
            )
            connection = pika.BlockingConnection(parameters)
            channel = connection.channel()
            channel.queue_declare(queue=QUEUE_NAME, durable=True)
            logging.info("Connected to RabbitMQ successfully!")
            return connection, channel
        except pika.exceptions.AMQPConnectionError as e:
            if attempt == max_retries:
                logging.error("Could not connect to RabbitMQ. Exiting.")
                raise e
            logging.warning(f"RabbitMQ not ready yet ({e}). Retrying in {retry_delay}s...")
            time.sleep(retry_delay)


def generate_tower_telemetry(tower_id: int) -> dict:
    """Generates synthetic RAN cell tower telemetry metrics."""
    is_stressed = random.random() < 0.10  # 10% chance of high stress state

    return {
        "tower_id": f"TOWER-{tower_id:03d}",
        "timestamp": time.time(),
        "prb_usage_pct": round(
            random.uniform(85.0, 99.0) if is_stressed else random.uniform(20.0, 75.0), 2
        ),
        "handover_failure_rate": round(
            random.uniform(0.15, 0.45) if is_stressed else random.uniform(0.01, 0.05), 3
        ),
        "tx_power_dbm": round(random.uniform(43.0, 46.0), 1),
        "call_drop_rate": round(
            random.uniform(0.08, 0.25) if is_stressed else random.uniform(0.001, 0.03), 4
        ),
        "equipment_temp_c": round(
            random.uniform(65.0, 85.0) if is_stressed else random.uniform(35.0, 55.0), 1
        ),
    }


def start_streaming():
    connection, channel = connect_rabbitmq()
    logging.info(f"[Producer Running] Streaming live cell tower telemetry to '{QUEUE_NAME}'...")
    logging.info("Press Ctrl + C to stop.\n")

    try:
        while True:
            for tower_id in range(1, 51):
                telemetry_data = generate_tower_telemetry(tower_id)
                payload = json.dumps(telemetry_data)

                channel.basic_publish(
                    exchange="",
                    routing_key=QUEUE_NAME,
                    body=payload,
                    properties=pika.BasicProperties(delivery_mode=2),  # Persistent message
                )

            logging.info("[Pushed Batch] Emitted telemetry frame for 50 towers...")
            time.sleep(2)

    except KeyboardInterrupt:
        logging.info("[Producer Stopping] Closing RabbitMQ connection...")
    finally:
        if connection and not connection.is_closed:
            connection.close()


if __name__ == "__main__":
    try:
        start_streaming()
    except KeyboardInterrupt:
        logging.info("Producer stopped by user.")