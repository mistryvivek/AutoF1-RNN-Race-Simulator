import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from final_f1_dataset import CustomF1Dataloader, RACE_COLUMNS_TO_EXTRACT
from shared_functions import labeling_stats, continous_stats

def decision_tree_model():
    # Flatten all laps into [n_laps, n_features]
    X_train = np.concatenate([x.numpy() for x in train_loader], axis=0)
    X_test = np.concatenate([x.numpy() for x in test_loader], axis=0)

    # --- Select features and targets ---
    target_cols = {
        "PitNow": RACE_COLUMNS_TO_EXTRACT.index("PitNow"),
        "Compound": RACE_COLUMNS_TO_EXTRACT.index("Compound"),
        "LapTime": RACE_COLUMNS_TO_EXTRACT.index("LapTime"),
        "SpeedI1": RACE_COLUMNS_TO_EXTRACT.index("SpeedI1"),
        "SpeedI2": RACE_COLUMNS_TO_EXTRACT.index("SpeedI2"),
        "SpeedFL": RACE_COLUMNS_TO_EXTRACT.index("SpeedFL"),
        "SpeedST": RACE_COLUMNS_TO_EXTRACT.index("SpeedST"),
        "Speed": RACE_COLUMNS_TO_EXTRACT.index("Speed"),
        "RPM": RACE_COLUMNS_TO_EXTRACT.index("RPM"),
        "nGear": RACE_COLUMNS_TO_EXTRACT.index("nGear"),
        "Throttle": RACE_COLUMNS_TO_EXTRACT.index("Throttle"),
        "DistanceAhead": RACE_COLUMNS_TO_EXTRACT.index("DistanceToDriverAhead"),
        "DistanceBehind": RACE_COLUMNS_TO_EXTRACT.index("DistanceToDriverBehind"),
    }

    # Remove target columns from features for model input
    feature_indices = [i for i in range(X_train.shape[1]) if i not in target_cols.values()]
    feature_names = [RACE_COLUMNS_TO_EXTRACT[i] for i in feature_indices]
    X_train_feat = X_train[:, feature_indices]
    X_test_feat = X_test[:, feature_indices]

    X_train_df = pd.DataFrame(X_train_feat, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_feat, columns=feature_names)

    # --- Decision Tree for PitNow (binary classification) ---
    print("==== PIT DECISION METRICS (PitNow, Decision Tree) ====")
    y_train_pit = X_train[:, target_cols["PitNow"]]
    y_test_pit = X_test[:, target_cols["PitNow"]]
    dt_pit = DecisionTreeClassifier(max_depth=2, random_state=42)
    dt_pit.fit(X_train_df, y_train_pit)
    pit_preds = dt_pit.predict(X_test_df)
    labeling_stats(y_test_pit, pit_preds, pit_now=True)

    # --- Decision Tree for Compound (classification) ---
    print("\n==== COMPOUND DECISION METRICS (Decision Tree) ====")
    y_train_compound = X_train[:, target_cols["Compound"]]
    y_test_compound = X_test[:, target_cols["Compound"]]
    dt_compound = DecisionTreeClassifier(max_depth=2, random_state=42)
    dt_compound.fit(X_train_df, y_train_compound)
    compound_preds = dt_compound.predict(X_test_df)
    labeling_stats(y_test_compound, compound_preds)

    # --- Decision Tree for nGear (classification) ---
    print("\n==== GEAR DECISION METRICS (Decision Tree) ====")
    y_train_gear = X_train[:, target_cols["nGear"]]
    y_test_gear = X_test[:, target_cols["nGear"]]
    dt_gear = DecisionTreeClassifier(max_depth=2, random_state=42)
    dt_gear.fit(X_train_df, y_train_gear)
    gear_preds = dt_gear.predict(X_test_df)
    labeling_stats(y_test_gear, gear_preds)

    # --- Decision Tree for continuous variables ---
    for var in [
        "LapTime", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
        "Speed", "RPM", "Throttle", "DistanceAhead", "DistanceBehind"
    ]:
        print(f"\n==== {var.upper()} METRICS (Decision Tree) ====")
        y_train_var = X_train[:, target_cols[var]]
        y_test_var = X_test[:, target_cols[var]]
        dt_reg = DecisionTreeRegressor(max_depth=2, random_state=42)
        dt_reg.fit(X_train_df, y_train_var)
        var_preds = dt_reg.predict(X_test_df)
        continous_stats(y_test_var, var_preds)

# --- Load preprocessed data using your dataloader ---
print("DATASET 1")
train_loader = CustomF1Dataloader(dataset_type=1, file_path='3a_csv_datasets_2a')
test_loader = CustomF1Dataloader(dataset_type=1, file_path='3a_csv_datasets_2b')

decision_tree_model()

# --- Load preprocessed data using your dataloader ---
print("DATASET 2")
train_loader = CustomF1Dataloader(dataset_type=2, file_path='3a_csv_datasets_2a')
test_loader = CustomF1Dataloader(dataset_type=2, file_path='3a_csv_datasets_2b')

decision_tree_model()

# --- Load preprocessed data using your dataloader ---
print("DATASET 3")
train_loader = CustomF1Dataloader(dataset_type=3, file_path='3a_csv_datasets_2a')
test_loader = CustomF1Dataloader(dataset_type=3, file_path='3a_csv_datasets_2b')

decision_tree_model()

# --- Load preprocessed data using your dataloader ---
print("DATASET 4")
train_loader = CustomF1Dataloader(dataset_type=4, file_path='3a_csv_datasets_2a')
test_loader = CustomF1Dataloader(dataset_type=4, file_path='3a_csv_datasets_2b')

decision_tree_model()
