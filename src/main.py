from core.load_dataset import load_dataset
from core.asset_inventory import get_assets

from data_validation.timestamp_validator import validate_timestamps

from dependency_runner import *
from dependency_runner_mi import *
from correlation_runner import *
from xgboost_runner import *

from consensus_runner import run_consensus
from multiscope_consensus_runner import run_multiscope_consensus
from dependency_graph_runner import run_dependency_graph

from automatic_soft_sensor_runner import run_automatic_soft_sensor
from rf_enhanced_soft_sensor_runner import run_rf_enhanced_soft_sensor
from xgb_soft_sensor_runner import run_xgb_soft_sensor

from confidence_runner import run_confidence
from dependency_guided_xgb_runner import run_dependency_guided_xgb


from dependency_stability_runner import run_algorithm_agreement





## Initial Settings ... ##

print("Loading dataset...")
df = load_dataset("./data/swat_normal.csv")

print()
assets = get_assets(df)

print(f"Total Assets: {len(assets)}")
print()

# validate_timestamps(df)

### 1.1 Dependency Discovery ###
# run_dependency_discovery(df, assets)  

### 1.2 Dependency Discovery Mutual Information ###
# run_dependency_discovery_mi(df, assets)

### 1.3 Dependency Discovery Correlation ###
# run_dependency_discovery_correlation(df, assets)

### 1.3 Dependency Discovery Correlation ###
# run_dependency_discovery_xgboost(df,assets)

# run_consensus()
# print("\nRunning multi-scope consensus...")
# run_multiscope_consensus()

# run_dependency_graph()


# run_automatic_soft_sensor(df)
# run_rf_enhanced_soft_sensor(df)
# run_xgb_soft_sensor(df)

# run_confidence()
# run_dependency_guided_xgb(df)

print("\nRunning algorithm agreement analysis...")
run_algorithm_agreement()