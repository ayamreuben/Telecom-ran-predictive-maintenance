import numpy as np
import pandas as pd
import seaborn as sns
import sqlite3
import matplotlib.pyplot as plt
import plotly.express as px


print("Initializing Network Exploratory Data Analysis Engine...")

##data extracction
conn = sqlite3.connect('telecom_network.db')

df_towers = pd.read_sql_query('SELECT * FROM tower_metadata; ', conn)
df_logs = pd.read_sql_query('SELECT * FROM hourly_telemetry; ', conn)
conn.close()

print(f'load {len(df_towers)} towers and {len(df_logs)} telemetry log lines. ')

#data cleaning and structural formatting

print ('\n checking the missing metadata values...')
print (df_towers.isnull().sum())

df_towers['hardware_vendor'] = df_towers['hardware_vendor'].fillna('Unknown_Vendor')
df_master = pd.merge(df_logs, df_towers, on='tower_id', how='inner')
df_master['timestamp'] = pd.to_datetime(df_master['timestamp'])

#statistical vector tracking
print('\n calculating network health metrics...')

print("Master Data Columns:", df_master.columns.tolist())
print("Logs Data Columns:", df_logs.columns.tolist())

avg_temp = np.mean(df_master['CPU_temperature_c'])
max_drop_rate = np.max(df_master['dropped_call_rate'])

print(f' network-wide average cpu temperature: {avg_temp: .2f} C')
print(f'peak network dropped cell rate recorded: {max_drop_rate * 100: .2f} %')

#static graph production (seaborn)

print('generating performance correlation plots...')
plt.figure(figsize=(10,6))

sns.scatterplot(x= 'CPU_temperature_c', y= 'dropped_call_rate', data=df_master, hue= 'hardware_vendor', alpha = 0.6)
plt.title("Impact of Core Processor Heating on Call Drop Frequencies")
plt.xlabel('CPU Temperature (C)')
plt.ylabel('Dropped Call  Rate')
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig('temperature_vs_drops.png', dpi=300)
plt.close()

print("saved static insight asset: 'temperature_vs_drops.png'")
print('Building interactinve geographical telemetry map...')

df_tower_perf = df_master.groupby(['tower_id', 'latitude', 'longitude', 'region', 'hardware_vendor']).agg({
    'dropped_call_rate': 'mean', 
    'traffic_volume_gb': 'sum'

}).reset_index()

fig = px.scatter_mapbox(
    df_tower_perf,
    lat='latitude',
    lon='longitude',
    size='traffic_volume_gb',
    color='dropped_call_rate',
    color_continuous_scale=px.colors.sequential.Cividis,
    hover_data=['region', 'hardware_vendor'],
    zoom=5.5,
    title='Interactive Network Health Topology Map'
)

fig.update_layout(mapbox_style= 'open-street-map')
fig.update_layout(margin={'r':0, 't':40, 'l':0, 'b':0})
fig.write_html('network health map.html')
print("saved interactive asset: 'network health map.html'")
print('\n week 2 EDA phase executed successfully!')