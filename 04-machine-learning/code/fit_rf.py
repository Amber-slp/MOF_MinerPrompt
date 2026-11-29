"""Refit a Selected106 RF validation fold from its archived GAN training vectors."""
import argparse
import json

import common as c
import joblib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=0, choices=range(106), metavar="0..105")
    i = parser.parse_args().fold
    x, y, conductivity, ids, _ = c.load_data()
    train = np.delete(np.arange(len(ids)), i)
    pre = c.Preprocessor().fit(x[train], y[train])
    cache = joblib.load(c.ROOT / "cache/gan_folds" / ("heldout_%03d.joblib" % i))
    assert np.array_equal(cache["train"], train) and np.array_equal(cache["test"], [i])
    assert np.array_equal(cache["gan_source_ids"], ids[train[c.core_mask(conductivity[train])]])
    assert np.array_equal(cache["feature_indices"], pre.indices)
    samples = (cache["synthetic_X"], cache["synthetic_y"])
    features, labels, weights = c.training_arrays(pre.transform(x[train]), y[train], samples)
    model = c.estimator("random_forest", 42).fit(features, labels, sample_weight=weights)
    probability = float(model.predict_proba(pre.transform(x[[i]]))[0, 1])
    expected = float(cache["reference_probabilities"]["core140"][0])
    np.testing.assert_allclose(probability, expected, rtol=0, atol=1e-12)
    print(json.dumps(dict(heldout_record=ids[i], training_records=len(train), p_high=probability)))


if __name__ == "__main__":
    main()
