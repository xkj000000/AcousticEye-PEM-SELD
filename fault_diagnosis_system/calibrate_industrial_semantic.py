"""Validate semantic TF-guided localization with independent multisource scenes."""
from pathlib import Path
import sys,os,tempfile,json
import numpy as np,joblib
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from models.industrial_neural import NeuralIndustrial
from models.industrial_semantic import FaultSaliency,SemanticSpatialMap,choose_semantic_directions
from models.industrial_joint import model_key
from train_industrial_ownership import scene,metrics
from data.public_background import fetch_public_music

def examples(model,music,split,count,seed,indexes):
    rng=np.random.default_rng(seed);explainer=FaultSaliency(model);spatial=SemanticSpatialMap();cases=[]
    for i in range(count):
        raw,truth=scene(rng,indexes,i,music=music)
        mono=resample_poly(raw[:,0],1,3)
        verdict=model.classify_samples(mono)
        if verdict['is_fault']:
            mask,verdict=explainer.explain(mono,steps=2)
            a,b=spatial.response(raw,mask)
        else:a=np.zeros(90);b=np.zeros(90)
        cases.append(dict(target=a,complement=b,truth=truth,global_fault=verdict['is_fault']))
        if (i+1)%8==0:print('SEMANTIC_SCENES',split,i+1,flush=True)
    return cases

def evaluate(cases,beta,relative,minimum):
    values=[];rows=[]
    for case in cases:
        chosen=choose_semantic_directions(case['target'],case['complement'],beta,relative,minimum) if case['global_fault'] else []
        begin=len(values);values.extend(np.ones(len(chosen)))
        rows.append(dict(start=begin,end=len(values),angles=[r['angle'] for r in chosen],truth=case['truth']))
    return metrics(np.asarray(values),rows,.5)

def main():
    directory=Path(__file__).with_name('models')
    with tempfile.TemporaryDirectory(prefix='pem-semantic-validation-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        pools,manifest=fetch_public_music(splits=('validation','test'))
        model=NeuralIndustrial(directory/'industrial_unified_beats_v1.joblib')
        val=examples(model,pools['validation'],'validation',32,114422,np.arange(136,161))
        best=None
        for beta in (0,.5,1):
            for relative in (.2,.4,.6,.8):
                for minimum in (.005,.01,.02,.04):
                    report=evaluate(val,beta,relative,minimum)
                    merit=2*report['tp']-2*report['fp']-report['fn']
                    if best is None or merit>best[0]:best=(merit,beta,relative,minimum,report)
        _,beta,relative,minimum,validation=best
        print('SEMANTIC_VALIDATION',json.dumps(dict(beta=beta,relative=relative,minimum=minimum,metrics=validation)),flush=True)
        test=examples(model,pools['test'],'test',48,226633,np.arange(171,226))
        quality=evaluate(test,beta,relative,minimum)
        print('SEMANTIC_TEST',json.dumps(quality),flush=True)
        payload=dict(schema='acousticeye.semantic-fault-localization.v1',model_key=model_key(model),
                     steps=2,beta=beta,relative=relative,minimum_contrast=minimum,validation=validation,test=quality,
                     source_count_fixed=False,synthetic=True,field_validated=False,quality_gate_passed=False,
                     attribution='positive integrated gradients over logmel; handcrafted feature gradients omitted')
        output=directory/'industrial_semantic_directions_v1.joblib';partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
