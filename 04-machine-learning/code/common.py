# -*- coding: utf-8 -*-
"""Portable, train-only preprocessing and fixed model comparison settings."""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key]='1'
import json,hashlib,warnings
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,f1_score,matthews_corrcoef,confusion_matrix,brier_score_loss

ROOT=Path(__file__).resolve().parents[1]
SEEDS=list(range(42,52))
GAN_SEED=500042
THRESHOLD=1e-4
MARGIN=.3
N_SYNTHETIC=140
SYNTHETIC_WEIGHT=.1
MODEL_NAMES={
    'random_forest':'Random Forest','extra_trees':'Extra Trees','logistic':'Logistic Regression',
    'svm_linear':'SVM (linear)','svm_rbf':'SVM (RBF)','gaussian_nb':'Gaussian Naive Bayes',
    'gradient_boosting':'Gradient Boosting','hist_gradient_boosting':'HistGradientBoosting',
    'adaboost':'AdaBoost','xgboost':'XGBoost','lightgbm':'LightGBM','catboost':'CatBoost'}
DETERMINISTIC={'logistic','gaussian_nb','hist_gradient_boosting'}

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@lru_cache(maxsize=1)
def selected106_config():
    return json.loads((Path(__file__).with_name("selected106.json")).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_data():
    import pandas as pd
    from make_features import from_smiles

    dataset = ROOT / "data/dataset.csv"
    frame = pd.read_csv(dataset, dtype=str, keep_default_na=False)
    columns = ["SMILES", "Conductivity (S cm⁻¹)", "Conductivity class"]
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError("Missing dataset columns: " + ", ".join(sorted(missing)))
    rows = [tuple(value.strip() for value in row) for row in frame[columns].itertuples(index=False, name=None)]
    config = selected106_config()
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != config["ordered_inputs_sha256"]:
        raise ValueError("The CSV model inputs or their order differ from the archived Selected106 folds.")

    smiles, conductivity, class_names = zip(*rows)
    # For a reported bound such as <1e-10, the historical model used the stated bound's numeric value.
    sigma = np.asarray([float(value.lstrip("<≤>=≥ ").strip()) for value in conductivity])
    y = np.asarray([{"Low": 0, "High": 1}[name] for name in class_names])
    names = config["feature_names"]
    ids = np.asarray(config["record_ids"])
    x = np.vstack([from_smiles(value, names) for value in smiles])
    assert x.shape == (106, 183) and len(set(ids)) == 106
    assert np.array_equal(y, (sigma >= THRESHOLD).astype(int)) and np.bincount(y).tolist() == [45, 61]
    return x, y, sigma, ids, names


class Preprocessor:
    def fit(self,x,y):
        self.nonempty=np.flatnonzero(np.isfinite(x).any(0));self.imputer=SimpleImputer(strategy='median')
        z=self.imputer.fit_transform(x[:,self.nonempty]);self.keep=np.flatnonzero(np.var(z,axis=0)>1e-12)
        self.scaler=StandardScaler();self.Z=self.scaler.fit_transform(z[:,self.keep])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');fs=f_classif(self.Z,y)[0]
        order=np.argsort(-np.nan_to_num(fs,nan=-1.,posinf=1e100,neginf=-1.),kind='mergesort')
        self.columns=np.sort(order[:16]);self.indices=self.nonempty[self.keep][self.columns]
        return self
    def transform(self,x):
        return self.scaler.transform(self.imputer.transform(x[:,self.nonempty])[:,self.keep])[:,self.columns]
    def state(self):
        return dict(nonempty=self.nonempty,keep=self.keep,columns=self.columns,indices=self.indices,
                    imputer=self.imputer,scaler=self.scaler)

def transform(state,x):
    return state['scaler'].transform(state['imputer'].transform(x[:,state['nonempty']])[:,state['keep']])[:,state['columns']]

def core_mask(sigma):return np.abs(np.log10(sigma)-np.log10(THRESHOLD))>=MARGIN

def training_arrays(z,y,syn=None):
    if syn is None:zz=z;yy=y;w=np.ones(len(y))
    else:
        a,b=syn;assert a.shape==(140,16) and np.bincount(b).tolist()==[70,70]
        zz=np.vstack([z,a]);yy=np.r_[y,b];w=np.r_[np.ones(len(y)),np.full(140,SYNTHETIC_WEIGHT*len(y)/140)]
        assert abs(w[len(y):].sum()/len(y)-SYNTHETIC_WEIGHT)<1e-12
    w*=len(y)/(2*np.bincount(yy,weights=w))[yy]
    assert np.allclose(np.bincount(yy,weights=w),len(y)/2.)
    return zz,yy,w

def estimator(name,seed=42):
    # Fixed conservative configurations; no search on held-out observations.
    from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier,HistGradientBoostingClassifier,AdaBoostClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.naive_bayes import GaussianNB
    if name=='random_forest':return RandomForestClassifier(n_estimators=400,max_depth=6,min_samples_leaf=2,max_features='sqrt',class_weight=None,random_state=seed,n_jobs=1)
    if name=='extra_trees':return ExtraTreesClassifier(n_estimators=400,max_depth=6,min_samples_leaf=2,max_features='sqrt',class_weight=None,random_state=seed,n_jobs=1)
    if name=='logistic':return LogisticRegression(C=1.,solver='lbfgs',max_iter=3000,random_state=seed)
    if name in ['svm_linear','svm_rbf']:return SVC(C=1.,kernel='linear' if name=='svm_linear' else 'rbf',gamma='scale',probability=True,random_state=seed)
    if name=='gaussian_nb':return GaussianNB(var_smoothing=1e-9)
    if name=='gradient_boosting':return GradientBoostingClassifier(n_estimators=200,learning_rate=.03,max_depth=2,min_samples_leaf=3,subsample=.8,random_state=seed)
    if name=='hist_gradient_boosting':return HistGradientBoostingClassifier(max_iter=150,learning_rate=.05,max_depth=3,max_leaf_nodes=7,min_samples_leaf=8,l2_regularization=1.,early_stopping=False,random_state=seed)
    if name=='adaboost':return AdaBoostClassifier(n_estimators=200,learning_rate=.05,random_state=seed)
    if name=='xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300,learning_rate=.03,max_depth=2,min_child_weight=2,subsample=.8,colsample_bytree=.8,reg_lambda=2,objective='binary:logistic',eval_metric='logloss',use_label_encoder=False,n_jobs=1,random_state=seed,verbosity=0)
    if name=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=8,reg_lambda=2,verbosity=-1,n_jobs=1,random_state=seed,deterministic=True,force_col_wise=True)
    if name=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=400,learning_rate=.03,depth=3,l2_leaf_reg=5,loss_function='Logloss',bootstrap_type='Bernoulli',subsample=.8,thread_count=1,random_seed=seed,verbose=False,allow_writing_files=False)
    raise ValueError(name)

def metrics(y,p):
    pred=(p>=.5).astype(int);cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return dict(accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
        auc=float(roc_auc_score(y,p)),macro_f1=float(f1_score(y,pred,average='macro')),mcc=float(matthews_corrcoef(y,pred)),
        brier=float(brier_score_loss(y,p)),low_recall=float(tn/(tn+fp)),high_recall=float(tp/(tp+fn)),correct=int((y==pred).sum()),confusion=cm.tolist())

def frozen_parameters():
    # XGBoost uses NaN for its missing sentinel; encode it as text in strict JSON.
    def safe(v):
        if isinstance(v,dict):return {k:safe(a) for k,a in v.items()}
        if isinstance(v,(list,tuple)):return [safe(a) for a in v]
        if isinstance(v,(float,np.floating)) and not np.isfinite(v):return str(v)
        return v
    return safe({name:estimator(name,42).get_params(deep=False) for name in MODEL_NAMES})

def comparison_protocol():
    load_data()  # Confirm the CSV matches the archived fold protocol's input.
    return dict(n=106,threshold=THRESHOLD,class_counts=[45,61],features='Train-only corrected183 -> ANOVA16, fitted afresh in each105-row training fold.',
        validation='106 leave-one-record-out folds; every original evaluated normally at probability>=0.5. No boundary credit, deletion or probability-threshold tuning.',
        gan_sources='Exclude ONLY GAN-source rows within +/-0.3log10 of1e-4 S/cm; retain all105 real classifier training rows.',
        gan=dict(seed=GAN_SEED,n=140,classes=[70,70],max_epochs=3000,patience=28,min_delta=.001,check_interval=50,
                 stop='Original training-loss criterion; clone and restore best generator state. No heldout labels enter stopping.'),
        weighting='Raw synthetic weight sums to10% of real count, then balance effective total class weights, identically for every method. All methods use sample_weight directly.',
        classifiers=MODEL_NAMES,classifier_seeds=SEEDS,deterministic_methods=sorted(DETERMINISTIC),
        deterministic_note='Fit deterministic methods once per fold and condition, repeat their identical predictions across seed slots; zero SD is not zero uncertainty.',
        svm_note='SVC probabilities use LIBSVM internal training-only calibration. Duplicated/nearby synthetic rows can affect its internal calibration; all external test rows remain excluded.',
        primary='Pure augmentation; matched no-augmentation controls for every algorithm. Probability blends are secondary and do not enter primary winner selection.',
        selection='Rank mean augmented LOO accuracy, then AUC, then balanced accuracy; choose full-fit seed42 before results. Also report separate AUC leader. No best-seed selection.',
        hyperparameters='Fixed in estimator(); no Bayes search or nested method selection. Algorithms and GAN seed variation are not independently validated.',
        lineage='Current selected106 includes five previously approved measurement substitutions; not untouched original106. Previous measurement/features/method exploration remains.',
        data_sha256=selected106_config()['archived_npz_sha256'])
