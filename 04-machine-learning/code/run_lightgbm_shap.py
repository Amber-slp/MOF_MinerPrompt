import argparse
import json
import os
from pathlib import Path
import types
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, GraphDescriptors
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = (
    "MaxAbsEStateIndex",
    "MaxEStateIndex",
    "MinAbsEStateIndex",
    "MinEStateIndex",
    "qed",
    "MolWt",
    "HeavyAtomMolWt",
    "ExactMolWt",
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "FpDensityMorgan1",
    "FpDensityMorgan2",
    "FpDensityMorgan3",
    "AvgIpc",
    "BalabanJ",
    "BertzCT",
    "Chi0",
    "Chi0n",
    "Chi0v",
    "Chi1",
    "Chi1n",
    "Chi1v",
    "Chi2n",
    "Chi2v",
    "Chi3n",
    "Chi3v",
    "Chi4n",
    "Chi4v",
    "HallKierAlpha",
    "log1p_Ipc",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "LabuteASA",
    "SMR_VSA1",
    "SMR_VSA10",
    "SMR_VSA2",
    "SMR_VSA3",
    "SMR_VSA4",
    "SMR_VSA5",
    "SMR_VSA6",
    "SMR_VSA7",
    "SMR_VSA8",
    "SMR_VSA9",
    "SlogP_VSA1",
    "SlogP_VSA10",
    "SlogP_VSA11",
    "SlogP_VSA12",
    "SlogP_VSA2",
    "SlogP_VSA3",
    "SlogP_VSA4",
    "SlogP_VSA5",
    "SlogP_VSA6",
    "SlogP_VSA7",
    "SlogP_VSA8",
    "SlogP_VSA9",
    "TPSA",
    "EState_VSA1",
    "EState_VSA10",
    "EState_VSA11",
    "EState_VSA2",
    "EState_VSA3",
    "EState_VSA4",
    "EState_VSA5",
    "EState_VSA6",
    "EState_VSA7",
    "EState_VSA8",
    "EState_VSA9",
    "VSA_EState1",
    "VSA_EState10",
    "VSA_EState2",
    "VSA_EState3",
    "VSA_EState4",
    "VSA_EState5",
    "VSA_EState6",
    "VSA_EState7",
    "VSA_EState8",
    "VSA_EState9",
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumAliphaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticRings",
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAromaticRings",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles",
    "NumSaturatedRings",
    "RingCount",
    "MolLogP",
    "MolMR",
    "fr_Al_COO",
    "fr_Al_OH",
    "fr_Al_OH_noTert",
    "fr_ArN",
    "fr_Ar_COO",
    "fr_Ar_N",
    "fr_Ar_NH",
    "fr_Ar_OH",
    "fr_COO",
    "fr_COO2",
    "fr_C_O",
    "fr_C_O_noCOO",
    "fr_C_S",
    "fr_HOCCN",
    "fr_Imine",
    "fr_NH0",
    "fr_NH1",
    "fr_NH2",
    "fr_N_O",
    "fr_Ndealkylation1",
    "fr_Ndealkylation2",
    "fr_Nhpyrrole",
    "fr_SH",
    "fr_aldehyde",
    "fr_alkyl_carbamate",
    "fr_alkyl_halide",
    "fr_allylic_oxid",
    "fr_amide",
    "fr_amidine",
    "fr_aniline",
    "fr_aryl_methyl",
    "fr_azide",
    "fr_azo",
    "fr_barbitur",
    "fr_benzene",
    "fr_benzodiazepine",
    "fr_bicyclic",
    "fr_diazo",
    "fr_dihydropyridine",
    "fr_epoxide",
    "fr_ester",
    "fr_ether",
    "fr_furan",
    "fr_guanido",
    "fr_halogen",
    "fr_hdrzine",
    "fr_hdrzone",
    "fr_imidazole",
    "fr_imide",
    "fr_isocyan",
    "fr_isothiocyan",
    "fr_ketone",
    "fr_ketone_Topliss",
    "fr_lactam",
    "fr_lactone",
    "fr_methoxy",
    "fr_morpholine",
    "fr_nitrile",
    "fr_nitro",
    "fr_nitro_arom",
    "fr_nitro_arom_nonortho",
    "fr_nitroso",
    "fr_oxazole",
    "fr_oxime",
    "fr_para_hydroxylation",
    "fr_phenol",
    "fr_phenol_noOrthoHbond",
    "fr_phos_acid",
    "fr_phos_ester",
    "fr_piperdine",
    "fr_piperzine",
    "fr_priamide",
    "fr_prisulfonamd",
    "fr_pyridine",
    "fr_quatN",
    "fr_sulfide",
    "fr_sulfonamd",
    "fr_sulfone",
    "fr_term_acetylene",
    "fr_tetrazole",
    "fr_thiazole",
    "fr_thiocyan",
    "fr_thiophene",
    "fr_unbrch_alkane",
    "fr_urea",
)
PUBLIC_COLUMNS = {
    "SMILES": "smiles",
    "Conductivity (S cm⁻¹)": "conductivity_S_cm",
    "Conductivity class": "class",
}
COLUMNS = ("smiles", "conductivity_S_cm", "class")
CONDUCTIVITY_THRESHOLD = 1e-4
N_FEATURES = 16


def bertz_complexity(molecule):
    def bond_order(i, j, bond_types):
        bond = molecule.GetBondBetweenAtoms(int(i), int(j))
        if bond.GetBondType() == Chem.BondType.DATIVE:
            return float(bond.GetBondTypeAsDouble())
        return GraphDescriptors._LookUpBondOrder(i, j, bond_types)

    original = GraphDescriptors.BertzCT
    namespace = dict(original.__globals__, _LookUpBondOrder=bond_order)
    calculate = types.FunctionType(original.__code__, namespace, argdefs=original.__defaults__)
    return float(calculate(molecule))


def make_descriptors(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid SMILES: {}".format(smiles))
    values = []
    for name in FEATURE_NAMES:
        try:
            if name == "BertzCT":
                value = bertz_complexity(Chem.Mol(molecule))
            elif name == "log1p_Ipc":
                value = np.log1p(Descriptors.Ipc(molecule))
            else:
                value = float(getattr(Descriptors, name)(molecule))
        except (ValueError, RuntimeError, TypeError, ZeroDivisionError, OverflowError):
            value = np.nan
        values.append(value if np.isfinite(value) else np.nan)
    return np.asarray(values, dtype=float)


def prepare_fold(train, labels, test):
    observed = np.flatnonzero(np.isfinite(train).any(axis=0))
    imputer = SimpleImputer(strategy="median")
    filled = imputer.fit_transform(train[:, observed])
    varying = np.flatnonzero(np.var(filled, axis=0) > 1e-12)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(filled[:, varying])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f_scores = f_classif(scaled, labels)[0]
    f_scores = np.nan_to_num(f_scores, nan=-1.0, posinf=1e100, neginf=-1.0)
    order = np.argsort(-f_scores, kind="mergesort")
    columns = np.sort(order[:N_FEATURES])
    testing = imputer.transform(test[:, observed])[:, varying]
    return scaled[:, columns], scaler.transform(testing)[:, columns], observed[varying[columns]], testing[0, columns]


def high_class_shap(classifier, sample):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")
        explainer = shap.TreeExplainer(classifier)
        values = explainer.shap_values(sample)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    return values[0], float(np.asarray(explainer.expected_value).reshape(-1)[-1])


def run_loocv(descriptors, labels):
    count, dimension = descriptors.shape
    probabilities = np.zeros(count)
    base_values = np.zeros(count)
    contributions = np.zeros((count, dimension))
    feature_mask = np.zeros((count, dimension), dtype=bool)
    display_values = np.full((count, dimension), np.nan)
    for train, test in LeaveOneOut().split(descriptors):
        i = test[0]
        target = labels[train]
        x_train, x_test, indices, display = prepare_fold(descriptors[train], target, descriptors[test])
        weights = len(target) / (2 * np.bincount(target, minlength=2)[target])
        classifier = LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=8, reg_lambda=2, n_jobs=1, random_state=42,
            deterministic=True, force_col_wise=True, verbosity=-1,
        )
        classifier.fit(x_train, target, sample_weight=weights)
        probabilities[i] = classifier.predict_proba(x_test)[0, 1]
        values, base_values[i] = high_class_shap(classifier, x_test)
        raw_margin = classifier.predict(x_test, raw_score=True)[0]
        if not np.isclose(base_values[i] + values.sum(), raw_margin, rtol=0, atol=1e-10):
            raise RuntimeError("SHAP additivity check failed at row {}".format(i + 1))
        contributions[i, indices] = values
        feature_mask[i, indices] = True
        display_values[i, indices] = display
    return probabilities, contributions, base_values, feature_mask, display_values


def plot_selected_beeswarm(contributions, display, mask, columns, labels, *, subtitle):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list('feature_value', ['#306cb3', '#9c83bf', '#df4a6a'])
    fig, ax = plt.subplots(figsize=(8.8, 6.8))
    fig.subplots_adjust(left=.37, right=.86, bottom=.15, top=.83)
    plotted = contributions[:, columns][mask[:, columns]]
    extent = max(float(np.max(np.abs(plotted))), 1e-4)
    bin_width = 2 * extent / 55
    rng = np.random.default_rng(31415)
    for row, col in enumerate(columns):
        values = contributions[mask[:, col], col]
        feature_values = display[mask[:, col], col]
        bins = np.rint(values / bin_width).astype(int)
        offsets = np.zeros(len(values))
        for bin_number in np.unique(bins):
            members = rng.permutation(np.flatnonzero(bins == bin_number))
            step = np.arange(len(members))
            offsets[members] = ((step + 1) // 2) * np.where(step % 2 == 1, 1, -1)
        height = max(4, np.max(np.abs(offsets)))
        low, high = np.percentile(feature_values, [5, 95])
        if low == high:
            low, high = feature_values.min(), feature_values.max()
        colors = np.full(len(values), .5) if low == high else np.clip((feature_values - low) / (high - low), 0, 1)
        ax.axhline(row, color='#d7dce2', linewidth=.6, linestyle=':', zorder=0)
        ax.scatter(values, row + .29 * offsets / height, c=colors, cmap=cmap,
                   norm=Normalize(0, 1), s=17, alpha=.84, linewidths=0, zorder=2)
    ax.axvline(0, color='#83909e', linewidth=.8, zorder=1)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - .45, -.55)
    ax.tick_params(axis='y', length=0, pad=8)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('OOF SHAP value for high conductivity (log-odds)', labelpad=10)
    ax.set_title('Out-of-fold TreeSHAP', loc='left', fontweight='bold', fontsize=17, pad=27)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes,
            ha='left', va='bottom', color='#536273', fontsize=10)
    cax = fig.add_axes((.91, .22, .018, .55))
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax, ticks=[0, 1])
    bar.set_ticklabels(['Low', 'High'])
    bar.ax.tick_params(length=0, labelsize=9)
    bar.outline.set_visible(False)
    bar.ax.set_title('Feature\nvalue', color='#536273', fontsize=9, pad=8)
    return fig



def write_results(output, data, labels, probabilities, contributions, base_values, feature_mask, display_values):
    output.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= 0.5).astype(int)
    pd.DataFrame({
        "row_number": np.arange(1, len(data) + 1),
        "smiles": data.smiles,
        "true_class": labels,
        "predicted_class": predictions,
        "probability_high": probabilities,
        "base_log_odds": base_values,
    }).to_csv(output / "loo_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(contributions, columns=FEATURE_NAMES, index=np.arange(1, len(data) + 1)).rename_axis(
        "row_number"
    ).to_csv(output / "oof_shap_values.csv", encoding="utf-8-sig")

    counts = feature_mask.sum(axis=0)
    absolute = np.abs(contributions)
    mean_selected = np.divide(
        np.where(feature_mask, absolute, 0.0).sum(axis=0), counts,
        out=np.full(len(counts), np.nan), where=counts > 0,
    )
    ranking = pd.DataFrame({
        "feature_index": np.arange(len(FEATURE_NAMES)),
        "feature": FEATURE_NAMES,
        "fold_count": counts,
        "fold_fraction": counts / len(data),
        "mean_absolute_shap": mean_selected,
        "mean_abs_shap_all_folds": absolute.mean(axis=0),
        "core": counts / len(data) >= 0.8,
    }).sort_values(
        ["mean_absolute_shap", "fold_count", "feature"],
        ascending=[False, False, True], na_position="last",
    )
    top = ranking.loc[ranking.core].head(8)
    ranking["shown_in_beeswarm"] = ranking.index.isin(top.index)
    ranking.to_csv(output / "feature_importance.csv", index=False, encoding="utf-8-sig")
    columns = top.feature_index.to_numpy()
    labels_for_plot = top.feature.tolist()
    fig = plot_selected_beeswarm(
        contributions, display_values, feature_mask, columns, labels_for_plot,
        subtitle="{} leave-one-out predictions | Dots show folds where selected".format(len(data)),
    )
    fig.savefig(output / "oof_shap_beeswarm.png", dpi=300, facecolor="white")
    plt.close(fig)

    metrics = {
        "n": len(data),
        "conductivity_threshold_S_cm": CONDUCTIVITY_THRESHOLD,
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser()
    default_csv = Path(__file__).resolve().parents[1] / "data" / "work_dataset.csv"
    parser.add_argument("csv", type=Path, nargs="?", default=default_csv)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    data = pd.read_csv(args.csv, encoding="utf-8-sig", keep_default_na=False, float_precision="round_trip")
    if set(PUBLIC_COLUMNS).issubset(data.columns):
        data = data.loc[:, list(PUBLIC_COLUMNS)].rename(columns=PUBLIC_COLUMNS)
        data["class"] = data["class"].replace({"Low": "0", "High": "1"})
    if tuple(data.columns) != COLUMNS:
        raise ValueError("Expected columns: {}".format(", ".join(COLUMNS)))
    conductivity_text = data.conductivity_S_cm.astype(str)
    upper_bound = conductivity_text.str.startswith("<").to_numpy()
    conductivity = pd.to_numeric(conductivity_text.str.lstrip("<"), errors="raise").to_numpy(dtype=float)
    if not np.isfinite(conductivity).all() or (conductivity <= 0).any():
        raise ValueError("Conductivity must be finite and positive")
    labels = pd.to_numeric(data["class"], errors="raise").to_numpy()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Class must be 0 or 1")
    labels = labels.astype(int)
    if (upper_bound & (conductivity > CONDUCTIVITY_THRESHOLD)).any():
        raise ValueError("An upper bound above the cutoff does not determine a class")
    if not np.array_equal(labels, conductivity > CONDUCTIVITY_THRESHOLD):
        raise ValueError("Class does not match the conductivity threshold")
    if np.bincount(labels, minlength=2).min() < 2:
        raise ValueError("Leave-one-out requires at least two rows in each class")
    RDLogger.DisableLog("rdApp.warning")
    descriptors = np.vstack([make_descriptors(smiles) for smiles in data.smiles])
    write_results(args.output, data, labels, *run_loocv(descriptors, labels))


if __name__ == "__main__":
    main()

