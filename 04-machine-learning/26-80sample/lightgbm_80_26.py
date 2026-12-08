"""Check the archived LightGBM estimators against the public 26-row test table."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    metadata = json.loads((HERE / "models/metadata_20251028_110128.json").read_bytes())
    obj = joblib.load(HERE / "models/lgb_model_20251028_110128.joblib")
    estimator = obj
    if isinstance(obj, dict):
        estimator = next(item for item in obj.values() if hasattr(item, "predict"))
    target = "conductivity_class"
    test = pd.read_csv(HERE / "set/test_set_20251028_123020.csv")
    train = pd.read_csv(HERE / "set/augmented_work_set_20251028_123020.csv")
    features = test.columns.drop(target).tolist()
    assert len(features) == metadata["feature_count"] == 48
    positional = ["Column_" + str(i) for i in range(len(features))]
    assert estimator.feature_name_ in (features, positional)
    # The published checkpoint has positional column names. Use the public CSV order.
    if len(train) != 200 or len(test) != 26 or train.columns.drop(target).tolist() != features:
        raise ValueError("Expected the published 200-row training and 26-row test tables with matching feature order.")
    encoder = LabelEncoder().fit(train[target])
    if args.refit:
        estimator = clone(estimator).fit(train[features].to_numpy(), encoder.transform(train[target]))
    predicted = estimator.predict(test[features].to_numpy())
    assert estimator.classes_.tolist() == list(range(len(encoder.classes_)))
    predicted = encoder.inverse_transform(predicted)
    correct = int((predicted == test[target]).sum())
    print(json.dumps({
        "test_rows": len(test),
        "correct": correct,
        "accuracy": correct / len(test),
    }, indent=2))


if __name__ == "__main__":
    main()
