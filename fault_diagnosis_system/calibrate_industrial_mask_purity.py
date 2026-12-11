"""Select TF purity using validation only, with source-count-stratified oracle controls."""
from pathlib import Path
import sys,os,tempfile,json,copy
import numpy as np,joblib
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from models.industrial_neural import NeuralIndustrial
from models.industrial_mask import LearnedFaultSpatial
from train_industrial_mask import source_pools,mixture,spatial_metrics,field_audit
from data.public_background import fetch_public_music

VARIANTS=[(floor,power) for floor in (0.,.2) for power in (1.,2.,4.)]

def cases_for(localizer,pool,music,number,seed,split):
    rng=np.random.default_rng(seed);learned={v:[] for v in VARIANTS};ideal={v:[] for v in VARIANTS}
    for i in range(number):
        duplicate=np.random.default_rng();duplicate.bit_generator.state=copy.deepcopy(rng.bit_generator.state)
        total=max(int(duplicate.integers(1,6)),i%4)
        raw,truth,known=mixture(pool,music,rng,i,spatial=True,return_oracle=True)
        verdict,mask=localizer.semantic_features(raw)
        for floor,power in VARIANTS:
            for source,output,active in ((mask,learned,verdict['is_fault']),(known,ideal,bool(truth))):
                focused=np.clip((source-floor)/(1-floor),0,1)**power
                a,b=localizer.capon.response(raw,focused)
                output[(floor,power)].append(dict(target=a,complement=b,truth=truth,global_fault=active,
                                       strength=float(np.quantile(source,.95)),total_sources=total))
        if (i+1)%8==0:print('TF_PURITY_CASES',split,i+1,flush=True)
    return learned,ideal

def select(cases):
    best=None
    for (floor,power),rows in cases.items():
        for beta in (0.,.5,1.):
            for relative in (.2,.4,.6,.8):
                for minimum in (.005,.02):
                    for strength in (0.,.3,.5):
                        profile=dict(spatial_method='capon',mask_floor=floor,mask_power=power,beta=beta,relative=relative,
                                     minimum_contrast=minimum,minimum_mask_strength=strength)
                        report=spatial_metrics(rows,profile);merit=2*report['tp']-2*report['fp']-report['fn']
                        if best is None or merit>best[0]:best=(merit,profile,report)
    return best[1:]

def stratified(cases,profile):
    return {name:spatial_metrics([c for c in cases if predicate(c['total_sources'])],profile)
            for name,predicate in [('up_to_3_total',lambda n:n<=3),('4_or_5_total',lambda n:n>3)]}

def main():
    directory=Path(__file__).with_name('models');seen={}
    with tempfile.TemporaryDirectory(prefix='pem-tf-purity-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        music,_=fetch_public_music(splits=('validation','test'))
        pools={s:source_pools(s,seen) for s in ('validation','test')}
        detector=NeuralIndustrial(directory/'industrial_unified_beats_joint_v2.joblib');localizer=LearnedFaultSpatial(detector)
        val,ideal_val=cases_for(localizer,pools['validation'],music['validation'],32,44551,'validation')
        profile,validation=select(val);oracle_profile,oracle_validation=select(ideal_val)
        test,ideal_test=cases_for(localizer,pools['test'],music['test'],48,44552,'test')
        key=(profile['mask_floor'],profile['mask_power']);ik=(oracle_profile['mask_floor'],oracle_profile['mask_power'])
        quality=spatial_metrics(test[key],profile);oracle_quality=spatial_metrics(ideal_test[ik],oracle_profile)
        print('TF_PURITY_TEST',json.dumps(dict(profile=profile,validation=validation,test=quality,
                                              by_source_count=stratified(test[key],profile))),flush=True)
        print('TF_PURITY_ORACLE',json.dumps(dict(profile=oracle_profile,test=oracle_quality,
                                                by_source_count=stratified(ideal_test[ik],oracle_profile),deployed=False)),flush=True)
        localizer.profile=profile;actual=field_audit(localizer)
        payload=dict(detector.payload)
        payload.update(spatial_profile=profile,spatial_validation=validation,spatial_test=quality,recording_audit=actual,
                       spatial_test_by_count=stratified(test[key],profile),
                       oracle_geometry_control=dict(profile=oracle_profile,test=oracle_quality,deployed=False),
                       quality_gate_passed=False,version='industrial-unified-beats-joint-v3')
        output=directory/'industrial_unified_beats_joint_v3.joblib';partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()
if __name__=='__main__':main()
