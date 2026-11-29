# -*- coding: utf-8 -*-
"""Run the portable106 LOO comparison; cached train-only GAN pools or regenerate."""
import common as c
import argparse,time,json,contextlib,io
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import joblib

def one_fold(i,regenerate=False,refit_rf=False):
    protocol=c.comparison_protocol();ph=__import__('hashlib').sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    dest=c.ROOT/'results/folds'/('heldout_%03d.joblib'%i)
    if dest.exists():
        d=joblib.load(dest);assert d['protocol_sha256']==ph
        if (not regenerate or d['gan_regenerated']) and (not refit_rf or d.get('rf_refitted',False)):return
    x,y,sigma,ids,names=c.load_data();tr=np.delete(np.arange(106),i)
    pre=c.Preprocessor().fit(x[tr],y[tr]);z=pre.transform(x[tr]);zt=pre.transform(x[[i]])
    cached=joblib.load(c.ROOT/'cache/gan_folds'/('heldout_%03d.joblib'%i))
    assert np.array_equal(cached['train'],tr) and cached['heldout_id']==ids[i]
    assert np.array_equal(cached['feature_indices'],pre.indices)
    assert np.array_equal(cached['z_train'],z) and np.array_equal(cached['z_test'],zt)
    assert np.array_equal(cached['gan_source_ids'],ids[tr[c.core_mask(sigma[tr])]])
    a,b=cached['synthetic_X'],cached['synthetic_y'];audit=cached['earlystop']
    if regenerate:
        from gan import fit_generate
        a,b,audit,_=fit_generate(z[c.core_mask(sigma[tr])],y[tr][c.core_mask(sigma[tr])])
        assert np.array_equal(a,cached['synthetic_X']) and np.array_equal(b,cached['synthetic_y'])
    arrays={'none':c.training_arrays(z,y[tr]),'core140':c.training_arrays(z,y[tr],(a,b))}
    pp={};times={};fits=0
    for name in c.MODEL_NAMES:
        tick=time.time();pp[name]={}
        for condition,(zz,yy,w) in arrays.items():
            if name=='random_forest' and not refit_rf:
                pp[name][condition]=cached['reference_probabilities'][condition].copy()
                continue
            seeds=[42] if name in c.DETERMINISTIC else c.SEEDS
            values=[]
            for seed in seeds:
                model=c.estimator(name,seed)
                with contextlib.redirect_stdout(io.StringIO()):model.fit(zz,yy,sample_weight=w)
                p=float(model.predict_proba(zt)[0,list(model.classes_).index(1)]);assert np.isfinite(p) and 0<=p<=1
                values.append(p);fits+=1
            pp[name][condition]=np.repeat(values,10) if len(values)==1 else np.asarray(values)
            if name=='random_forest':assert np.array_equal(pp[name][condition],cached['reference_probabilities'][condition])
        times[name]=time.time()-tick
    dest.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(index=i,heldout_id=ids[i],train=tr,test=np.array([i]),feature_indices=pre.indices,
        probabilities=pp,seconds_by_model=times,new_fits=fits,gan_earlystop=audit,gan_regenerated=regenerate,
        rf_refitted=refit_rf,protocol_sha256=ph),dest,compress=3)

def collect():
    _,y,_,ids,names=c.load_data();p={name:{condition:np.zeros((10,106)) for condition in ['none','core140']} for name in c.MODEL_NAMES}
    fitcount=0;times={name:0. for name in c.MODEL_NAMES};seen=np.zeros(106,int);feature=[]
    for i in range(106):
        d=joblib.load(c.ROOT/'results/folds'/('heldout_%03d.joblib'%i))
        assert d['heldout_id']==ids[i] and np.array_equal(d['train'],np.delete(np.arange(106),i)) and np.array_equal(d['test'],[i])
        seen[i]+=1;fitcount+=d['new_fits']
        for name in c.MODEL_NAMES:
            for condition in ['none','core140']:p[name][condition][:,i]=d['probabilities'][name][condition]
            times[name]+=d['seconds_by_model'][name]
        feature.extend(dict(heldout_id=ids[i],feature=names[j]) for j in d['feature_indices'])
    assert (seen==1).all();rows=[];seedrows=[];predrows=[]
    for name,conditions in p.items():
        conditions['blend50']=(conditions['none']+conditions['core140'])/2
        for condition,prob in conditions.items():
            rr=[]
            for r,seed in enumerate(c.SEEDS):
                v=c.metrics(y,prob[r]);rr.append(v);seedrows.append(dict(model=name,condition=condition,seed=seed,**v))
                predrows.extend(dict(model=name,condition=condition,seed=seed,record_id=rid,y_true=int(y[i]),p_high=float(prob[r,i]),prediction=int(prob[r,i]>=.5)) for i,rid in enumerate(ids))
            row=dict(model=name,model_label=c.MODEL_NAMES[name],condition=condition,deterministic=name in c.DETERMINISTIC,correct_each_seed=[v['correct'] for v in rr],
                confusion_mean=np.mean([v['confusion'] for v in rr],axis=0).tolist(),total_fit_seconds=times[name])
            for metric in ['accuracy','balanced_accuracy','auc','macro_f1','mcc','brier','low_recall','high_recall']:
                row[metric]=float(np.mean([v[metric] for v in rr]));row[metric+'_sd']=float(np.std([v[metric] for v in rr],ddof=1))
            rows.append(row)
    for row in rows:
        baseline=next(v for v in rows if v['model']==row['model'] and v['condition']=='none')
        row['accuracy_gain_vs_same_model_none']=row['accuracy']-baseline['accuracy'];row['auc_gain_vs_same_model_none']=row['auc']-baseline['auc']
    primary=[r for r in rows if r['condition']=='core140'];rank=lambda r:(round(r['accuracy'],13),r['auc'],r['balanced_accuracy'])
    choices=dict(best_accuracy=max(primary,key=rank),best_auc=max(primary,key=lambda r:(r['auc'],round(r['accuracy'],13))),
        best_no_augmentation=max([r for r in rows if r['condition']=='none'],key=rank),best_blend=max([r for r in rows if r['condition']=='blend50'],key=rank))
    c.dump(c.ROOT/'results/summary.json',dict(choices=choices,summary=rows,new_classifier_fits=fitcount))
    for name,values in [('all_methods',rows),('per_seed',seedrows),('oof_predictions',predrows),('selected_features_per_fold',feature)]:
        pd.DataFrame(values).to_csv(c.ROOT/'results'/(name+'.csv'),index=False,encoding='utf-8-sig')
    # Exact archived RF control and augmentation reproduction.
    assert abs(next(r for r in primary if r['model']=='random_forest')['accuracy']-.7839622641509434)<1e-14
    assert abs(next(r for r in primary if r['model']=='random_forest')['auc']-.8277959927140254)<1e-14
    print(pd.DataFrame(primary).sort_values(['accuracy','auc'],ascending=False)[['model_label','accuracy','accuracy_sd','auc','accuracy_gain_vs_same_model_none']].to_string(index=False),flush=True)
    print('CHOICES '+json.dumps({k:v['model'] for k,v in choices.items()}),flush=True)

def save_final_models():
    from gan import fit_generate
    result=json.loads((c.ROOT/'results/summary.json').read_text(encoding='utf-8'))
    x,y,sigma,ids,names=c.load_data();pre=c.Preprocessor().fit(x,y);z=pre.transform(x);core=c.core_mask(sigma)
    a,b,audit,state=fit_generate(z[core],y[core]);zz,yy,w=c.training_arrays(z,y,(a,b))
    for suffix,values in [('raw',x[:,pre.indices]),('scaled',z)]:
        frame=pd.DataFrame(values,columns=[names[j] for j in pre.indices]);frame.insert(0,'record_id',ids);frame['sigma_S_cm']=sigma;frame['binary_class']=y
        frame.to_csv(c.ROOT/'results'/('full106_selected16_real_'+suffix+'.csv'),index=False,encoding='utf-8-sig')
    c.ROOT.joinpath('models').mkdir(exist_ok=True)
    joblib.dump(dict(generator=state,audit=audit,source_record_ids=ids[core],feature_names=[names[j] for j in pre.indices]),c.ROOT/'models/full106_GAN_checkpoint.joblib',compress=3)
    pd.DataFrame(a,columns=[names[j] for j in pre.indices]).assign(synthetic_class=b).to_csv(c.ROOT/'results/full106_synthetic140_scaled16.csv',index=False,encoding='utf-8-sig')
    selected=list(dict.fromkeys([result['choices']['best_accuracy']['model'],result['choices']['best_auc']['model'],'random_forest']))
    for name in selected:
        model=c.estimator(name,42).fit(zz,yy,sample_weight=w)
        bundle=dict(estimator=model,preprocessing=pre.state(),feature_names183=names,selected_feature_names16=[names[j] for j in pre.indices],
            selected_indices=pre.indices,model_name=name,classifier_seed=42,probability_cutoff=.5,conductivity_threshold=1e-4,
            training_record_ids=ids,gan_source_record_ids=ids[core],synthetic_n=140,gan_audit=audit,synthetic_raw_total_weight=.1,
            loo_metrics=next(v for v in result['summary'] if v['model']==name and v['condition']=='core140'),
            statement='Full106 refit for use; reported performance comes from10-seed LOO, not this training fit. Winner selected exploratorily on these106 records.')
        joblib.dump(bundle,c.ROOT/'models'/('%s_core140_full106.joblib'%name),compress=3)
    c.dump(c.ROOT/'models/model_index.json',dict(accuracy_leader=result['choices']['best_accuracy']['model'],auc_leader=result['choices']['best_auc']['model'],saved=selected,full_fit_seed=42))
    c.dump(c.ROOT/'results/full106_gan_audit.json',audit)
    print('SAVED FINAL '+','.join(selected),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8);parser.add_argument('--regenerate-gan',action='store_true');parser.add_argument('--refit-rf',action='store_true');parser.add_argument('--collect-only',action='store_true');parser.add_argument('--final-only',action='store_true');args=parser.parse_args()
    parameter_path=c.ROOT/'results/model_hyperparameters_seed42.json'
    parameters=c.frozen_parameters()
    if parameter_path.exists():assert json.loads(parameter_path.read_text(encoding='utf-8'))==parameters,'Model settings changed; use a separate experiment directory.'
    else:c.dump(parameter_path,parameters)
    if args.final_only:save_final_models();return
    protocol=c.comparison_protocol();dest=c.ROOT/'results/protocol_before_training.json'
    if dest.exists():assert json.loads(dest.read_text(encoding='utf-8'))==protocol
    else:c.dump(dest,protocol)
    tick=time.time()
    if not args.collect_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(one_fold,i,args.regenerate_gan,args.refit_rf) for i in range(106)]
            for n,f in enumerate(as_completed(futures),1):
                f.result()
                if n%4==0 or n==106:print('COMPLETE %d/106 folds; %.1fs'%(n,time.time()-tick),flush=True)
    collect();save_final_models();print('ALL MODELS COMPLETE %.1fs'%(time.time()-tick),flush=True)

if __name__=='__main__':main()
