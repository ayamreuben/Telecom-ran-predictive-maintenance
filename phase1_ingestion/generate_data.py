import pandas as pd
import numpy as np
from datetime import datetime, timedelta

print ('Generating telecom simulation datasets...')

# now generating the tower metadata for 100 sites
#Establishing the tower hardware metadata baseline

np.random.seed(42)
num_towers = 100

tower_ids = [f"TWR_{i:03d}" for i in range(1, num_towers + 1)]
regions = ['Greater Accra', 'Ashanti', 'Western', 'Northern', 'Central']
vendors = ['Huawei', 'Ericsson', 'Nokia']

tower_data = {'tower_id': tower_ids,
              'region': list(np.random.choice(regions, size=num_towers)),
              'latitude': list(np.random.uniform(4.5, 11.0, size=num_towers)),
              'longitude': list(np.random.uniform(-3.5, 1.2, size=num_towers)), 
              'hardware_vendor': list(np.random.choice(vendors, size=num_towers)),
              'installation_data': [datetime(2018, 1, 1) + timedelta(days=int(np.random.randint(0,2000))) for _ in range(num_towers)]
}

df_towers = pd.DataFrame(tower_data)

df_towers.loc[np.random.choice(num_towers, 5, replace=False), 'hardware_vendor'] = np.nan

df_towers.to_excel('tower_inventory.xlsx', index=False)

print("Saved 'tower_inventory.xlsx' (100 rows)")

#building the high-volume telemetry streaming logs

start_time = datetime(2026, 5, 1)

log_records = []

for i in range (10000):
    timestamp = start_time + timedelta(hours=i % 24, days=i//24)
    t_id = np.random.choice(tower_ids)
    cpu_temp= np.random.normal(55, 10)
    dropped_cells = np.random.exponential(0.02)

    if cpu_temp > 82:
        dropped_cells += np.random.uniform(0.15, 0.40)

    log_records.append({
        'log_id': f"LOG_{i:06d}",
        'timestamp': timestamp,
        'tower_id': t_id,
        'traffic_volume_gb': round(np.random.uniform(10, 500), 2),
        'dropped_call_rate': round(dropped_cells, 4),
        'CPU_temperature_c': round(cpu_temp, 2)
    })


df_logs = pd.DataFrame(log_records)

df_logs.to_csv("telemetry_logs.csv", index=False)

print("saved 'telemetry_logs.csv' (10,000 rows)")

