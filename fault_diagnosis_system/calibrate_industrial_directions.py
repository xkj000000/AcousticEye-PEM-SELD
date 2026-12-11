"""Calibrate direction ownership on held-out multi-source validation, then audit test."""
from pathlib import Path
import sys,os,tempfile,json
import joblib,numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from models.industrial_neural import NeuralIndustrial
from models.industrial_joint import model_key,scores_for_case,chosen_indices
from train_industrial_ownership import scene,metrics
from joint_localization import JointSpatialFrontEnd
from data.public_background import fetch_public_music

def examples(detector,music,split,number,seed,indexes):
    rng=np.random.default_rng(seed);front=JointSpatialFrontEnd();output=[]
    for case in range(number):
        raw,truth=scene(rng,indexes,case,music=music)
        rows=front.separate_evidence(raw,-1,include_residual=True)
        windows=[resample_poly(raw[:,0],1,3)]
        windows.extend(resample_poly(c[2],1,3) for c in rows)
        windows.extend(resample_poly(c[3],1,3) for c in rows)
        output.append(dict(features=detector.feature_matrix(windows),truth=truth,angles=[c[0] for c in rows]))
        if (case+1)%8==0:print('CANCELLATION_SCENES',split,case+1,flush=True)
    return output

def evaluate(detector,cases,minimum_beam,minimum_drop):
    values=[];metadata=[]
    for case in cases:
        original,beams,without=scores_for_case(detector,case['features'],len(case['angles']))
        chosen=chosen_indices(original,beams,without,detector.payload['fault_threshold'],minimum_beam,minimum_drop)
        begin=len(values);flags=np.zeros(len(beams));flags[chosen]=1;values.extend(flags)
        metadata.append(dict(start=begin,end=len(values),angles=case['angles'],truth=case['truth']))
    return metrics(np.asarray(values),metadata,.5)

def main():
    directory=Path(__file__).with_name('models')
    first=directory/'industrial_unified_beats_v1.joblib'
    with tempfile.TemporaryDirectory(prefix='pem-cancellation-validation-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        pools,music_manifest=fetch_public_music(splits=("validation","test"))
        detector=NeuralIndustrial(first)
        val=examples(detector,pools['validation'],'validation',32,114422,np.arange(136,161))
        test=examples(detector,pools['test'],'test',48,226633,np.arange(171,226))
        for name in ('industrial_unified_beats_v1.joblib','industrial_unified_beats_v2.joblib'):
            model_path=directory/name
            if not model_path.exists():continue
            model=NeuralIndustrial(model_path,encoder=detector.encoder)
            best=None
            for offset in (-.1,0,.1):
                beam=float(np.clip(model.payload['fault_threshold']+offset,.05,.95))
                for drop in (0,.25,.5,.75,1,1.5,2,3):
                    report=evaluate(model,val,beam,drop)
                    merit=2*report['tp']-2*report['fp']-report['fn']
                    if best is None or merit>best[0]:best=(merit,beam,drop,report)
            _,beam,drop,validation=best
            quality=evaluate(model,test,beam,drop)
            payload=dict(schema='acousticeye.directional-fault-evidence.v1',model_key=model_key(model),
                         minimum_global=model.payload['fault_threshold'],minimum_beam=beam,minimum_drop=drop,
                         validation=validation,test=quality,synthetic=True,field_validated=False,quality_gate_passed=False)
            output=model_path.with_name(model_path.stem+'_directions.joblib');partial=output.with_suffix('.tmp')
            try:joblib.dump(payload,partial,compress=3);partial.replace(output)
            finally:partial.unlink(missing_ok=True)
            print('CANCELLATION_VALIDATION',name,json.dumps(payload),flush=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
