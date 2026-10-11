import pytest
import numpy as np
import pandas as pd

def calculate_derived_features (traffic_volume, cpu_temp, temp_delta=0.0, traffic_spike=1.0):
    thermal_flag = 1 if cpu_temp > 82 else 0
    load_thermal_index = traffic_volume * cpu_temp
    return{
        "traffic_volume_gb": traffic_volume,
        "CPU_temperature_c": cpu_temp,
        "thermal_distress_flag": thermal_flag,
        "load_thermal_index": load_thermal_index,
        "temp_delta_1h": temp_delta,
        "traffic_spike": traffic_spike
    }

@pytest.mark.parametrize("traffic, temp, expected_flag, expected_index", [
    (50.0, 75.0, 0, 3750.0),
    (40.0, 85.0, 1, 3400.0),
    (10.0, 82.0, 0, 820.0),
])

def test_thermal_distress_and_load_index(traffic, temp, expected_flag, expected_index):
    features = calculate_derived_features(traffic, temp)
    assert features["thermal_distress_flag"] == expected_flag
    assert features["load_thermal_index"] == expected_index
