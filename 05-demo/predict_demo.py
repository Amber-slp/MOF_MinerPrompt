"""Load the archived Selected106 RF and predict from a ligand SMILES."""
import argparse
import json
from pathlib import Path
import sys

ML = Path(__file__).resolve().parents[1] / "04-machine-learning"
sys.path.insert(0, str(ML / "code"))

import common
import joblib
from make_features import from_smiles

CHECKPOINT = ML / "models/random_forest_core140_full106.joblib"
OH_DBT = "Oc1cc2c(cc1O)c1cc(O)c(O)c3c4cc(O)c(O)cc4c4c(O)c(O)cc2c4c13"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default=OH_DBT)
    args = parser.parse_args()
    bundle = joblib.load(CHECKPOINT)
    descriptors = from_smiles(args.smiles, bundle["feature_names183"]).reshape(1, -1)
    transformed = common.transform(bundle["preprocessing"], descriptors)
    rf = bundle["estimator"]
    high = float(rf.predict_proba(transformed)[0, list(rf.classes_).index(1)])
    print(json.dumps({
        "model": CHECKPOINT.name,
        "smiles": args.smiles,
        "p_high_uncalibrated": high,
        "class": "high" if high >= bundle["probability_cutoff"] else "low",
        "probability_cutoff": bundle["probability_cutoff"],
        "conductivity_threshold_S_cm": bundle["conductivity_threshold"],
    }, indent=2))


if __name__ == "__main__":
    main()
