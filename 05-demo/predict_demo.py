"""Load the bundled LightGBM model and predict from a ligand SMILES."""
import argparse
import json
from pathlib import Path
import joblib

ML = Path(__file__).resolve().parents[1] / "04-machine-learning"
CHECKPOINT = ML / "models/Cu106_Final_LightGBM.joblib"
OH_DBT = "Oc1cc2c(cc1O)c1cc(O)c(O)c3c4cc(O)c(O)cc4c4c(O)c(O)cc2c4c13"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default=OH_DBT)
    args = parser.parse_args()
    model = joblib.load(CHECKPOINT)
    try:
        high = float(model.predict_proba([args.smiles])[0, 1])
    except ValueError as error:
        parser.error(str(error))
    metadata = model.metadata
    cutoff = metadata["probability_cutoff"]
    print(json.dumps({
        "model_id": metadata["model_id"],
        "smiles": args.smiles,
        "p_high_uncalibrated": high,
        "class": "high" if high >= cutoff else "low",
        "probability_cutoff": cutoff,
        "conductivity_threshold_S_cm": metadata["conductivity_threshold_S_cm"],
        "high_class_rule": metadata["high_class_rule"],
    }, indent=2))


if __name__ == "__main__":
    main()
