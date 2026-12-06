import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(_key,'1')
import argparse,json,sys,types
from pathlib import Path
from functools import lru_cache
import numpy as np
from lightgbm import Booster
from rdkit import Chem
from rdkit.Chem import Descriptors,GraphDescriptors

HERE=Path(__file__).resolve().parent

def safe_bertz(mol):
    def lookup(i,j,bond_dict):
        bond=mol.GetBondBetweenAtoms(int(i),int(j))
        if bond.GetBondType()==Chem.BondType.DATIVE:return float(bond.GetBondTypeAsDouble())
        return GraphDescriptors._LookUpBondOrder(i,j,bond_dict)
    scope=GraphDescriptors.BertzCT.__globals__.copy();scope['_LookUpBondOrder']=lookup
    return float(types.FunctionType(GraphDescriptors.BertzCT.__code__,scope,argdefs=GraphDescriptors.BertzCT.__defaults__)(mol))

class Core140Predictor:
    def __init__(self,directory=None):
        self.directory=Path(directory) if directory else HERE
        self.info=json.loads((self.directory/'model_metadata.json').read_text(encoding='utf-8'))
        self.preprocessing=json.loads((self.directory/'preprocessing16.json').read_text(encoding='utf-8'))
        model_path=self.directory/'lightgbm.txt'
        self.model=Booster(model_file=str(model_path))
        self.names=self.preprocessing['feature_names'];self.medians=np.array(self.preprocessing['medians'])
        self.means=np.array(self.preprocessing['means']);self.scales=np.array(self.preprocessing['scales'])
        expected_features = 16
        objective = self.model.dump_model()["objective"].split()[0]
        if (len(self.names) != expected_features or self.names != self.info["feature_names"]
                or self.model.num_feature() != expected_features or objective != "binary"):
            raise ValueError("The bundled LightGBM model does not match its feature metadata.")
        for values in (self.medians, self.means, self.scales):
            if values.shape != (expected_features,) or not np.isfinite(values).all():
                raise ValueError("The bundled preprocessing statistics are invalid.")
        if (self.scales <= 0).any():
            raise ValueError("The bundled preprocessing scales must be positive.")

    def features(self,smiles):
        mol=Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms()==0:raise ValueError('Invalid or empty ligand SMILES.')
        if mol.GetNumAtoms()>512:raise ValueError('Ligand exceeds512 atoms; unsupported by this endpoint.')
        raw=[];imputed=[]
        for name in self.names:
            try:
                if name=='BertzCT':value=safe_bertz(Chem.Mol(mol))
                elif name=='log1p_Ipc':value=np.log1p(Descriptors.Ipc(mol))
                else:value=float(getattr(Descriptors,name)(mol))
            except Exception:value=np.nan
            raw.append(value if np.isfinite(value) else np.nan)
        raw=np.array(raw,dtype=float);missing=~np.isfinite(raw);imputed=[n for n,m in zip(self.names,missing) if m]
        filled=np.where(missing,self.medians,raw)
        z=(filled-self.means)/self.scales
        assert np.isfinite(z).all()
        return z.reshape(1,-1),Chem.MolToSmiles(mol),imputed

    def predict(self,smiles,metal='Cu'):
        if not isinstance(smiles,str) or not smiles.strip() or len(smiles)>10000:
            return {'status':'error','error':'Provide a nonempty ligand SMILES of at most10000 characters.','model_id':self.info['model_id']}
        if not isinstance(metal,str) or metal.strip().lower() not in ['cu','copper']:
            return {'status':'error','error':'This model is for Cu-coordinated MOFs only.','model_id':self.info['model_id']}
        smiles=smiles.strip()
        try:z,canonical,imputed=self.features(smiles)
        except ValueError as exc:return {'status':'error','error':str(exc),'model_id':self.info['model_id']}
        high=float(self.model.predict(z,num_threads=1)[0]);low=1-high;prediction=int(high>=.5)
        # confidence preserves the legacy API shape, but is an uncalibrated score.
        return dict(status='success',smiles=smiles,canonical_smiles=canonical,prediction=prediction,
            probabilities={'class_0':low,'class_1':high},confidence=max(low,high),confidence_is_calibrated=False,
            p_high_uncalibrated=high,p_low_uncalibrated=low,score_interpretation='Uncalibrated class score; not measured conductivity or calibrated confidence.',
            predicted_class='high' if prediction else 'low',class_labels={'class_0':'Low (<=1e-4 S/cm)','class_1':'High (>1e-4 S/cm)'},
            probability_cutoff=.5,conductivity_threshold_S_cm=1e-4,model_id=self.info['model_id'],
            applicability={'metal':'Cu','representation':'Ligand SMILES','topology_and_measurement_conditions_encoded':False,'independently_validated':False},
            imputed_descriptors=imputed)

    def predict_batch(self,smiles_list,metal='Cu'):
        if not isinstance(smiles_list,list) or not 1<=len(smiles_list)<=100:
            return {'status':'error','error':'Provide1-100 ligand SMILES per batch.','model_id':self.info['model_id']}
        results=[self.predict(smiles,metal) for smiles in smiles_list]
        return {'status':'success','model_id':self.info['model_id'],'count':len(results),'success_count':sum(r['status']=='success' for r in results),'results':results}

@lru_cache(maxsize=1)
def get_predictor():return Core140Predictor()

def web_predict(smiles_input,metal='Cu'):
    predictor=get_predictor()
    return predictor.predict_batch(smiles_input,metal) if isinstance(smiles_input,list) else predictor.predict(smiles_input,metal)

def handle_request(payload):
    if not isinstance(payload,dict):return {'status':'error','error':'Request must be a JSON object.'}
    if 'smilesList' in payload:return get_predictor().predict_batch(payload['smilesList'],payload.get('metal','Cu'))
    return get_predictor().predict(payload.get('smiles'),payload.get('metal','Cu'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('smiles',nargs='?');parser.add_argument('--json-stdin',action='store_true');parser.add_argument('--metadata',action='store_true');args=parser.parse_args()
    if args.metadata:result=get_predictor().info
    elif args.json_stdin:
        try:result=handle_request(json.load(sys.stdin))
        except (ValueError,TypeError):result={'status':'error','error':'Invalid JSON request.'}
    elif args.smiles is not None:result=web_predict(args.smiles)
    else:parser.error('Provide a SMILES argument, --json-stdin or --metadata.')
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
