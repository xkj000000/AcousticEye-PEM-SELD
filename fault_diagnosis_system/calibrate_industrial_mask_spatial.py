"""Separate learned-mask errors from geometry errors using an oracle control."""
from pathlib import Path
import os,sys,tempfile,json
import numpy as np,joblib
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from models.industrial_neural import NeuralIndustrial
from models.industrial_mask import LearnedFaultSpatial
from train_industrial_mask import source_pools,mixture,spatial_metrics,field_audit
from data.public_background import fetch_public_music

def cases_for(localizer,pool,music,number,seed,split):
    rng=np.random.default_rng(seed);learned={m:[] for m in ('srp','capon')};ideal={m:[] for m in learned}
    for case in range(number):
        raw,truth,oracle_mask=mixture(pool,music,rng,case,spatial=True,return_oracle=True)
        verdict,mask=localizer.semantic_features(raw)
        for name,spatial in [('srp',localizer.spatial),('capon',localizer.capon)]:
            a,b=spatial.response(raw,mask)
            learned[name].append(dict(target=a,complement=b,truth=truth,global_fault=verdict['is_fault'],strength=float(np.quantile(mask,.95))))
            a,b=spatial.response(raw,oracle_mask)
            ideal[name].append(dict(target=a,complement=b,truth=truth,global_fault=bool(truth),strength=1.))
        if (case+1)%8==0:print('MASK_ORACLE_CONTROL',split,case+1,flush=True)
    return learned,ideal

def select(cases):
    best=None
    for method,rows in cases.items():
        for beta in (0,.5,1):
            for relative in (.2,.4,.6,.8):
                for minimum in (.005,.01,.02,.04):
                    for strength in (0.,.3,.5):
                        profile=dict(spatial_method=method,beta=beta,relative=relative,minimum_contrast=minimum,minimum_mask_strength=strength)
                        quality=spatial_metrics(rows,profile)
                        merit=2*quality['tp']-2*quality['fp']-quality['fn']
                        if best is None or merit>best[0]:best=(merit,profile,quality)
    return best[1],best[2]

def main():
    directory=Path(__file__).with_name('models');seen={}
    with tempfile.TemporaryDirectory(prefix='pem-capon-mask-control-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        music,manifest=fetch_public_music(splits=('validation','test'))
        pools={s:source_pools(s,seen) for s in ('validation','test')}
        detector=NeuralIndustrial(directory/'industrial_unified_beats_joint_v1.joblib')
        localizer=LearnedFaultSpatial(detector)
        val,ideal_val=cases_for(localizer,pools['validation'],music['validation'],32,44551,'validation')
        profile,validation=select(val)
        ideal_profile,ideal_validation=select(ideal_val)
        test,ideal_test=cases_for(localizer,pools['test'],music['test'],48,44552,'test')
        quality=spatial_metrics(test[profile['spatial_method']],profile)
        ideal_quality=spatial_metrics(ideal_test[ideal_profile['spatial_method']],ideal_profile)
        print('LEARNED_CAPON_TEST',json.dumps(dict(profile=profile,validation=validation,test=quality)),flush=True)
        print('ORACLE_GEOMETRY_CONTROL',json.dumps(dict(profile=ideal_profile,validation=ideal_validation,test=ideal_quality,
                                                     uses_known_components=True,deployed=False)),flush=True)
        localizer.profile=profile
        actual=field_audit(localizer)
        payload=dict(detector.payload)
        payload.update(spatial_profile=profile,spatial_validation=validation,spatial_test=quality,
                       oracle_geometry_control=dict(profile=ideal_profile,test=ideal_quality,deployed=False),
                       recording_audit=actual,version='industrial-unified-beats-joint-v2',quality_gate_passed=False)
        output=directory/'industrial_unified_beats_joint_v2.joblib';partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
