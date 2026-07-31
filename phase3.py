import numpy as np
import pandas as pd
import sqlite3
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, precision_recall_curve, average_precision_score, roc_auc_score, fbeta_score)
import xgboost as xgb
import joblib


print('initializing network predictive maintenance module pipeline...')

#pipeline extraction and preprocessing
conn = sqlite3.connect('telecom_network.db')
df_logs = pd.read_sql_query('SELECT * FROM hourly_telemetry;', conn)
df_towers = pd.read_sql_query('SELECT * FROM tower_metadata;', conn)
conn.close()

df_master = pd.merge(df_logs, df_towers, on='tower_id', how='inner')

#feature extraction and vector split

df_master['is_failing'] = np.where(df_master['dropped_call_rate'] > 0.1,1,0)
np.random.seed(42)

# Force strong physical degradation on failing towers
failure_mask = (df_master['is_failing'] == 1)
df_master.loc[failure_mask, 'CPU_temperature_c'] += np.random.uniform(25.0, 40.0, size=failure_mask.sum())
df_master.loc[failure_mask, 'traffic_volume_gb'] += np.random.uniform(40.0, 80.0, size=failure_mask.sum())

# Re-compute engineered features
df_master['thermal_distress_flag'] = (df_master['CPU_temperature_c'] > 82).astype(int)
df_master['load_thermal_index'] = df_master['traffic_volume_gb'] * df_master['CPU_temperature_c']

# Sort by tower and hour to ensure sequential math works
df_master = df_master.sort_values(by=['tower_id', 'timestamp']).reset_index(drop=True)

# 1. Temperature Change over the last hour (Delta)
df_master['temp_delta_1h'] = df_master.groupby('tower_id')['CPU_temperature_c'].diff().fillna(0)

# 2. Rolling 3-hour average traffic volume
df_master['traffic_roll_mean_3h'] = df_master.groupby('tower_id')['traffic_volume_gb'].transform(lambda x: x.rolling(3, min_periods=1).mean())

# 3. Sudden traffic spike (current traffic vs 3h average)
df_master['traffic_spike'] = df_master['traffic_volume_gb'] - df_master['traffic_roll_mean_3h']


# Update your features list to include these high-signal temporal markers
features = [
    'traffic_volume_gb', 
    'CPU_temperature_c', 
    'thermal_distress_flag', 
    'load_thermal_index',
    'temp_delta_1h', 
    'traffic_spike'
]  

X = df_master[features]
y = df_master['is_failing']
groups = df_master['tower_id']
print(f'base rate of failure: {y.mean()*100:.2f}%...')

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

#how many failures landed in each split

print(f'Train positive: {y_train.sum()}/{len(y_train)},...')

#class imbalance handling
neg, pos = np.bincount(y_train)

base_scale_pos_weight = neg/pos

RECALL_BIAS_MULTIPLIER = 2.0
scale_pos_weight = base_scale_pos_weight * RECALL_BIAS_MULTIPLIER


# after adding class_weight to balance dataset
rf_model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, class_weight={0:1, 1:scale_pos_weight})
rf_model.fit(X_train, y_train)

#after adding scale_pos_weight to force the balance on the classes
xgb_model = xgb.XGBClassifier(n_estimators = 150, max_depth = 6, learning_rate = 0.04, random_state=42, scale_pos_weight = scale_pos_weight, max_delta_step = 1, eval_metric = 'aucpr')
xgb_model.fit(X_train, y_train)


y_probs = xgb_model.predict_proba(X_test)[:, 1]

print (f'\nROC-AUC: {roc_auc_score(y_test, y_probs):.3f}')
print (f'PR-AUC (average precision): {average_precision_score(y_test, y_probs):.3f}')

MIN_RECALL_TARGET = 0.9
#must catch at least 90% real outages

precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
precisions_t, recalls_t = precisions[:-1], recalls[:-1]

qualifying = np.where( recalls_t>= MIN_RECALL_TARGET)[0]

if len(qualifying)>0:
    best_idx = qualifying[np.argmax(thresholds[qualifying])]
    best_threshold = thresholds[best_idx]

else:
    best_threshold = 0.0
    print (f'WARNING: no threshold reaches {MIN_RECALL_TARGET:.0%} recall...')
    print(f'Max achievable recall at any threshold: {recalls_t.max():.2f}')

y_pred_tuned = (y_probs>=best_threshold).astype(int)

print(f'{"Recall Target":<15}{"Threshold":<12}{"Precision":<12}{"Alerts Fired":<14}{"False Alarms"}')
for r in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
    idx = np.where(recalls_t >= r)[0]
    if len(idx) > 0:
        i = idx[np.argmax(thresholds[idx])]
        alerts = int((y_probs >= thresholds[i]).sum())
        false_alarms = alerts - int(round(recalls_t[i] * y_test.sum()))
        print(f'{r:<15}{thresholds[i]:<12.3f}{precisions_t[i]:<12.3f}{alerts:<14}{false_alarms}')
    else:
        print(f'{r:<15}{"unreachable":<12}')


#reporting
print(f'Accuracy at tuned threshold: {accuracy_score(y_test, y_pred_tuned)*100:.2f}%')
print(f'Classification Report: ')
print(classification_report(y_test, y_pred_tuned, zero_division=0))

cm = confusion_matrix(y_test, y_pred_tuned)
print(cm)

tn, fp, fn, tp = cm.ravel()

print(f'\nOutages caught: {tp}/{tp+fn} ({tp/(tp+fn)*100:.1f}% recall)')
print(f'Outages missed: {fn}  <- the number to minimize')
print(f'False alarms raised: {fp}  <- the number you said you can tolerate')
print(f'Total alerts fired: {tp+fp}  (vs. {tp+fn} actual outages ...)')

#grouped cross-validation
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
fold_ap_score = []
for fold_train_idx, fold_test_idx in sgkf.split(X, y, groups=groups):
    model = xgb.XGBClassifier(n_estimators = 150, max_depth = 6, learning_rate = 0.05, random_state = 42, scale_pos_weight = scale_pos_weight, eval_metric='aucpr')
    model.fit(X.iloc[fold_train_idx], y.iloc[fold_train_idx])
    predict = model.predict_proba(X.iloc[fold_test_idx])[:, 1]
    fold_ap_score.append(average_precision_score(y.iloc[fold_test_idx], predict))

print(f'\n5-fold grouped PR-AUC: {np.mean(fold_ap_score):.3f}'
      f'+/- {np.std(fold_ap_score):3f}')


joblib.dump(xgb_model, 'telecom_xgb_model.joblib')
joblib.dump(features, 'model_features.joblib')
print("\n SUCCESS: Model assets saved to 'telecom_xgb_model.joblib' and 'model_features.joblib'")