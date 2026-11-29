# -*- coding: utf-8 -*-
"""Rebuild corrected183 descriptors from ligand SMILES, or verify all106."""
import argparse,hashlib,types
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem import Descriptors,GraphDescriptors
import common as c

def safe_bertz(mol):
    def lookup(i,j,bond_dict):
        bond=mol.GetBondBetweenAtoms(int(i),int(j))
        if bond.GetBondType()==Chem.BondType.DATIVE:return float(bond.GetBondTypeAsDouble())
        return GraphDescriptors._LookUpBondOrder(i,j,bond_dict)
    scope=GraphDescriptors.BertzCT.__globals__.copy();scope['_LookUpBondOrder']=lookup
    return float(types.FunctionType(GraphDescriptors.BertzCT.__code__,scope,argdefs=GraphDescriptors.BertzCT.__defaults__)(mol))

def from_smiles(smiles,names):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:raise ValueError('Invalid SMILES: '+str(smiles))
    out=[]
    for name in names:
        try:
            if name=='BertzCT':value=safe_bertz(Chem.Mol(mol))
            elif name=='log1p_Ipc':value=np.log1p(Descriptors.Ipc(mol))
            else:value=float(getattr(Descriptors,name)(mol))
        except Exception:value=np.nan
        out.append(value if np.isfinite(value) else np.nan)
    return np.asarray(out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify-dataset',action='store_true');parser.add_argument('--input');parser.add_argument('--output');args=parser.parse_args()
    config = c.selected106_config()
    names = config['feature_names']
    RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
    if args.verify_dataset:
        x, _, _, ids, _ = c.load_data()
        features = x.astype('<f8', copy=True)
        features[np.isnan(features)] = np.nan
        digest = hashlib.sha256(features.tobytes(order='C')).hexdigest()
        if digest != config['feature_matrix_sha256']:
            raise ValueError("Descriptors rebuilt from dataset.csv differ from the archived input array.")
        print("All {} records and {} descriptors match the archived model input.".format(len(ids), len(names)))
        return
    if not args.input or not args.output:
        parser.error("Use --verify-dataset or --input and --output.")
    source = pd.read_csv(args.input)
    smiles_column = 'SMILES' if 'SMILES' in source else 'canonical_smiles'
    if smiles_column not in source:
        parser.error("Input must contain SMILES or canonical_smiles.")
    raw = np.vstack([from_smiles(smiles, names) for smiles in source[smiles_column]])
    result = pd.DataFrame(raw, columns=names)
    if 'record_id' in source:result.insert(0,'record_id',source.record_id)
    result.to_csv(args.output,index=False,encoding='utf-8-sig')

if __name__=='__main__':main()
