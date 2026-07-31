import pandas as pd 
import sqlite3

print('initializing SQL Ingestion Pipeline')

conn = sqlite3.connect('telecom_network.db')

cursor = conn.cursor()

print ('creating database schemas and relationship constraints')

cursor.execute("""
CREATE TABLE IF NOT EXISTS tower_metadata (
    tower_id TEXT PRIMARY KEY,
    region TEXT,
    latitude REAL,
    longitude REAL,
    hardware_vendor TEXT,
    installation_data TEXT
);
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS hourly_telemetry (
    log_id TEXT PRIMARY KEY,
    timestamp TEXT,
    tower_id TEXT,
    traffic_volume_gb REAL,
    dropped_call_rate REAL,
    CPU_temperature_c REAL,
    FOREIGN KEY (tower_id) REFERENCES tower_meterdata(tower_id)
);
""")

conn.commit()

print('Reading local data files into Memory...')

df_towers = pd.read_excel('tower_inventory.xlsx')
df_logs = pd.read_csv('telemetry_logs.csv')

print ('pushing clean data frames into production SQL tables...')
df_towers.to_sql('tower_metadata', conn, if_exists='replace', index=False)
df_logs.to_sql('hourly_telemetry', conn, if_exists='replace', index=False)

print('running database verification query...')

test_query = "SELECT region, COUNT(*) as total_towers FROM tower_metadata GROUP BY region;"

df_result = pd.read_sql_query(test_query, conn)

print("\n--- INGESTION REPORT (Towers per Region) ---")
print(df_result)
print("--------------------------------------------")

conn.close()

print("\n✅ Phase 1 Ingestion Fully Complete! 'telecom_network.db' is live.")