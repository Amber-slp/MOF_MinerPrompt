# -*- coding: utf-8 -*-
"""Full-fit and honest held-out SHAP for accuracy leader and RF reference.

Tree ensembles: exact path-dependent TreeSHAP (weighted training node covers).
RF/ExtraTrees units are probability; boosted binary trees use raw log odds.
Other models: approximate probability KernelSHAP with real-only training background.
"""
import common as c
import argparse,json,time,warnings,contextlib,io
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib,shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TREE={'random_forest','extra_trees','gradient_boosting','hist_gradient_boosting','xgboost','lightgbm','catboost'}
PROB_TREES={'random_forest','extra_trees'}

def explain(model,name,z,background,seed):
    np.random.seed(seed)
    probability=model.predict_proba(z)[:,list(model.classes_).index(1)]
    if name in TREE:
        ex=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');values=ex.shap_values(z,check_additivity=True)
        ev=np.asarray(ex.expected_value).reshape(-1)
        if isinstance(values,list):v=np.asarray(values[1]);base=float(ev[1])
        else:
            v=np.asarray(values)
            if v.ndim==3:v=v[:,:,1]
            base=float(ev[-1])
        if name in PROB_TREES:target=probability;unit='probability';reference='Weighted training tree node covers (real + synthetic)'
        else:
            if name in ['gradient_boosting','hist_gradient_boosting']:target=model.decision_function(z)
            elif name=='xgboost':target=model.predict(z,output_margin=True)
            elif name=='lightgbm':target=model.predict(z,raw_score=True)
            else:target=model.predict(z,prediction_type='RawFormulaVal')
            target=np.asarray(target).reshape(-1);unit='log_odds';reference='Weighted training tree node covers (real + synthetic)'
            assert np.max(np.abs(1/(1+np.exp(-target))-probability))<2e-6
        method='TreeSHAP / tree_path_dependent'
    else:
        # Strictly select background from real classifier training rows only.
        take=np.random.RandomState(seed).choice(len(background),min(32,len(background)),replace=False)
        ex=shap.KernelExplainer(lambda a:model.predict_proba(a)[:,1],background[take],link='identity')
        with warnings.catch_warnings(),contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore');v=np.asarray(ex.shap_values(z,nsamples=256,l1_reg=0,silent=True))
        base=float(ex.expected_value);target=probability;unit='probability';reference='Up to32 real training rows; no synthetic background'
        method='Approximate KernelSHAP /256 coalition samples'
    error=float(np.max(np.abs(base+v.sum(1)-target)))
    assert v.shape==z.shape and np.isfinite(v).all() and error<2e-5,(name,error)
    return dict(values=v,base=base,target=target,probability=probability,unit=unit,method=method,reference=reference,additivity_error=error)

def loo_one(name,i):
    dest=c.ROOT/'results/shap/loo_checkpoints'/('%s_%03d.joblib'%(name,i))
    if dest.exists():return joblib.load(dest)
    x,y,sigma,ids,names=c.load_data();tr=np.delete(np.arange(106),i)
    cache=joblib.load(c.ROOT/'cache/gan_folds'/('heldout_%03d.joblib'%i));pre=c.Preprocessor().fit(x[tr],y[tr]);z=pre.transform(x[tr]);zt=pre.transform(x[[i]])
    assert np.array_equal(cache['feature_indices'],pre.indices)
    zz,yy,w=c.training_arrays(z,y[tr],(cache['synthetic_X'],cache['synthetic_y']))
    model=c.estimator(name,42).fit(zz,yy,sample_weight=w);d=explain(model,name,zt,z,420000+i)
    old=joblib.load(c.ROOT/'results/folds'/('heldout_%03d.joblib'%i));p=old['probabilities'][name]['core140'][0]
    assert abs(d['probability'][0]-p)<1e-12
    aligned=np.zeros(183);aligned[pre.indices]=d['values'][0]
    result=dict(index=i,record_id=ids[i],selected_indices=pre.indices,values183=aligned,base=d['base'],target=float(d['target'][0]),
        probability=float(d['probability'][0]),unit=d['unit'],method=d['method'],reference=d['reference'],additivity_error=d['additivity_error'],heldout_excluded=True)
    dest.parent.mkdir(parents=True,exist_ok=True);joblib.dump(result,dest,compress=3);return result

def save(fig,stem):
    for ext in ['png','pdf','svg']:fig.savefig(c.ROOT/'results/shap'/(stem+'.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)

def figures(values,raw,names,title,stem,unit):
    scale=100 if unit=='probability' else 1;v=scale*values;order=np.argsort(-np.abs(v).mean(0),kind='mergesort')[:16]
    xlabel='SHAP contribution to P(high) (percentage points)' if unit=='probability' else 'SHAP contribution to high-class log odds'
    fig,ax=plt.subplots(figsize=(10,7));rng=np.random.RandomState(42)
    for j,idx in enumerate(order):
        data=raw[:,idx];finite=np.isfinite(data);lo,hi=np.nanpercentile(data,[5,95]) if finite.any() else (0,1)
        color=np.clip((data-lo)/max(hi-lo,1e-12),0,1);jitter=rng.uniform(-.24,.24,len(v))
        ax.scatter(v[finite,idx],j+jitter[finite],c=color[finite],cmap='coolwarm',vmin=0,vmax=1,s=22,alpha=.8,edgecolors='none')
        if (~finite).any():ax.scatter(v[~finite,idx],j+jitter[~finite],c='#aaa',s=22)
        ax.axhline(j,c='#eee',lw=.6,zorder=0)
    ax.set_yticks(range(len(order)));ax.set_yticklabels([names[j] for j in order]);ax.invert_yaxis();ax.axvline(0,c='#777',lw=.8);ax.set_xlabel(xlabel);ax.set_title(title)
    fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1),cmap='coolwarm'),ax=ax,label='Feature value: low to high',pad=.02);fig.tight_layout();save(fig,stem+'_beeswarm')
    importance=np.abs(v).mean(0);fig,ax=plt.subplots(figsize=(9,7));ax.barh(range(len(order)),importance[order],color='#247e98');ax.set_yticks(range(len(order)));ax.set_yticklabels([names[j] for j in order]);ax.invert_yaxis();ax.set_xlabel('Mean absolute contribution ('+('percentage points' if unit=='probability' else 'log odds')+')');ax.set_title(title);ax.grid(axis='x',alpha=.2);fig.tight_layout();save(fig,stem+'_importance')
    return pd.DataFrame(dict(feature=names,mean_abs_SHAP=importance,unit='percentage_points' if unit=='probability' else 'log_odds')).sort_values('mean_abs_SHAP',ascending=False)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6);parser.add_argument('--full-only',action='store_true');args=parser.parse_args()
    plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    summary=json.loads((c.ROOT/'results/summary.json').read_text(encoding='utf-8'));x,y,sigma,ids,names=c.load_data()
    leaders=list(dict.fromkeys([summary['choices']['best_accuracy']['model'],summary['choices']['best_auc']['model'],'random_forest']))
    out=c.ROOT/'results/shap';out.mkdir(exist_ok=True);meta=[];tick=time.time()
    for name in leaders:
        bundle=joblib.load(c.ROOT/'models'/('%s_core140_full106.joblib'%name));z=c.transform(bundle['preprocessing'],x);d=explain(bundle['estimator'],name,z,z,420042)
        fn=bundle['selected_feature_names16'];indices=bundle['selected_indices']
        table=figures(d['values'],x[:,indices],fn,c.MODEL_NAMES[name]+' | Full106 training explanations',name+'_full106',d['unit'])
        table.to_csv(out/(name+'_full106_importance.csv'),index=False,encoding='utf-8-sig')
        np.savez_compressed(out/(name+'_full106_arrays.npz'),values=d['values'],base=d['base'],target=d['target'],probability=d['probability'],record_ids=ids,feature_names=np.array(fn),raw_features=x[:,indices])
        meta.append(dict(model=name,scope='Full106 training explanations; not validation',**{k:d[k] for k in ['unit','method','reference','additivity_error']}))
        print('SHAP FULL %s error%.3g'%(name,d['additivity_error']),flush=True)
    if not args.full_only:
        for name in list(dict.fromkeys([summary['choices']['best_accuracy']['model'],'random_forest'])):
            records=[None]*106
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs=[pool.submit(loo_one,name,i) for i in range(106)]
                for n,f in enumerate(as_completed(jobs),1):
                    d=f.result();records[d['index']]=d
                    if n%20==0 or n==106:print('SHAP LOO %s %d/106 elapsed%.1fs'%(name,n,time.time()-tick),flush=True)
            values=np.array([r['values183'] for r in records]);base=np.array([r['base'] for r in records]);target=np.array([r['target'] for r in records]);p=np.array([r['probability'] for r in records]);unit=records[0]['unit'];frequency=np.zeros(183,int)
            assert np.max(np.abs(base+values.sum(1)-target))<2e-5
            for r in records:frequency[r['selected_indices']]+=1
            table=figures(values,x,names,c.MODEL_NAMES[name]+' | Held-out106; classifier seed42',name+'_loo106',unit)
            table['selected_LOO_folds']=table.feature.map(dict(zip(names,frequency)));table.to_csv(out/(name+'_loo106_importance.csv'),index=False,encoding='utf-8-sig')
            np.savez_compressed(out/(name+'_loo106_arrays.npz'),values183=values,base=base,target=target,probability=p,record_ids=ids,feature_names183=np.array(names),selected_frequency=frequency)
            meta.append(dict(model=name,scope='Each of106 explained only by its105-real-row training fold; classifier seed42',unit=unit,method=records[0]['method'],reference=records[0]['reference'],additivity_error=float(np.max(np.abs(base+values.sum(1)-target))),probabilities_match_saved_LOO=True))
    c.dump(out/'verification.json',dict(explanations=meta,shap_version=shap.__version__,classifier_seed=42,
        notes='SHAP describes model associations, not physical causality. Correlated features share credit. LOO uses183 aligned coordinates, zero for features not selected in that fold. Training explanations do not establish prediction accuracy. Different output units must not be compared directly.'))
    print('SHAP COMPLETE %.1fs'%(time.time()-tick),flush=True)

if __name__=='__main__':main()
