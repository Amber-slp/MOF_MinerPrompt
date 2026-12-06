"""Load the bundled LightGBM model and predict from a ligand SMILES."""
import argparse
import json
from pathlib import Path
import sys

ML = Path(__file__).resolve().parents[1] / "04-machine-learning"
sys.path.insert(0, str(ML / "code"))
from core140_predictor import get_predictor

OH_DBT = "Oc1cc2c(cc1O)c1cc(O)c(O)c3c4cc(O)c(O)cc4c4c(O)c(O)cc2c4c13"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default=OH_DBT)
    args = parser.parse_args()
    predictor = get_predictor()
    result = predictor.predict(args.smiles)
    if result["status"] == "error":
        parser.error(result["error"])
    print(json.dumps({
        "model_id": result["model_id"],
        "smiles": args.smiles,
        "p_high_uncalibrated": result["p_high_uncalibrated"],
        "class": result["predicted_class"],
        "probability_cutoff": result["probability_cutoff"],
        "conductivity_threshold_S_cm": result["conductivity_threshold_S_cm"],
        "high_class_rule": predictor.info["high_class_rule"],
    }, indent=2))


if __name__ == "__main__":
    main()
