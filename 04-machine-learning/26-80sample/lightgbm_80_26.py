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
    train = pd.read_csv(HERE / "set/original_work_set_20251028_123020.csv")
    features = test.columns.drop(target).tolist()
    assert len(features) == metadata["feature_count"] == 48
    positional = ["Column_" + str(i) for i in range(len(features))]
    assert estimator.feature_name_ in (features, positional)
    # The published checkpoint has positional column names. Use the public CSV order.
    assert len(train) == 80 and len(test) == 26
    encoder = LabelEncoder().fit(train[target])
    if args.refit:
        augmented = pd.read_csv(HERE / "set/augmented_work_set_20251028_123020.csv")
        assert len(augmented) == 200 and augmented.columns.drop(target).tolist() == features
        estimator = clone(estimator).fit(augmented[features].to_numpy(), encoder.transform(augmented[target]))
    predicted = estimator.predict(test[features].to_numpy())
    assert estimator.classes_.tolist() == list(range(len(encoder.classes_)))
    predicted = encoder.inverse_transform(predicted)
    correct = int((predicted == test[target]).sum())
    set_of_train = set(train[features].itertuples(index=False, name=None))
    overlap = sum(tuple(x) in set_of_train for x in test[features].itertuples(index=False, name=None))
    print(json.dumps(dict(test_rows=len(test), correct=correct, accuracy=correct / len(test),
                          archived_metadata_accuracy=metadata["accuracy"],
                          accuracy_matches_metadata=abs(correct / len(test) - metadata["accuracy"]) < 1e-12,
                          model_uses_generic_feature_names=estimator.feature_name_ == positional,
                          exact_test_rows_with_training_feature_overlap=overlap), indent=2))


if __name__ == "__main__":
    main()
