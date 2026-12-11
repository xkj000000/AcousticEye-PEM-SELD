"""Select shared-encoder head weights using independent validation only."""
from pathlib import Path
import os,tempfile,json
import numpy as np,joblib
from threadpoolctl import threadpool_limits
from data.public_background import fetch_public_music
from models.industrial_neural import NeuralIndustrial
from train_industrial_music import encode_rows,metrics

def main():
    directory=Path(__file__).with_name('models');seen={}
    with tempfile.TemporaryDirectory(prefix='pem-shared-head-validation-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        first=NeuralIndustrial(directory/'industrial_unified_beats_v1.joblib')
        second=NeuralIndustrial(directory/'industrial_unified_beats_v2.joblib',encoder=first.encoder)
        pools,manifest=fetch_public_music(splits=('validation','test'))
        identities={row['index']:row['sha256'] for row in first.payload['public_music']['clips']}
        if any(identities[row['index']]!=row['sha256'] for row in manifest['clips']):
            raise ValueError('Independent source content changed')
        vx,vy=encode_rows(first.encoder,'validation',pools['validation'],seen,mixed_scenes=True)
        a=first.estimate_features(vx)['fault'];b=second.estimate_features(vx)['fault']
        best=None;baseline=None
        for weight in np.linspace(0,1,11):
            scores=weight*a+(1-weight)*b
            for cutoff in np.unique(np.r_[np.linspace(.05,.95,37),np.quantile(scores,np.linspace(.02,.98,49))]):
                report=metrics(scores,vy,cutoff)
                recall=report['tp']/max(1,report['tp']+report['fn'])
                specificity=report['tn']/max(1,report['tn']+report['fp'])
                merit=(min(recall,specificity),recall+specificity)
                if weight in (0.,1.) and (baseline is None or merit>baseline):baseline=merit
                if best is None or merit>best[0]:best=(merit,float(weight),float(cutoff),report)
        merit,weight,cutoff,validation=best
        print('SHARED_HEAD_VALIDATION',json.dumps(dict(first_weight=weight,cutoff=cutoff,metrics=validation,
                                                     exceeds_recalibrated_single_head=merit>baseline)),flush=True)
        tx,ty=encode_rows(first.encoder,'test',pools['test'],seen,mixed_scenes=True)
        test_scores=weight*first.estimate_features(tx)['fault']+(1-weight)*second.estimate_features(tx)['fault']
        test=metrics(test_scores,ty,cutoff)
        print('SHARED_HEAD_TEST',json.dumps(test),flush=True)
        payload=dict(first.payload)
        estimators=[]
        if weight:estimators.append((weight,first.payload['fault_model']))
        if weight<1:estimators.append((1-weight,second.payload['fault_model']))
        payload.update(estimators=estimators,fault_model=None,fault_threshold=cutoff,binary_validation=validation,binary_test=test,
                       binary_estimator='validation-selected shared-encoder heads',head_weights=[weight,1-weight],
                       version='industrial-unified-beats-blend-v1',quality_gate_passed=False,
                       test_suite='source-disjoint cross-section and matched 1-5-source scenes',
                       validation_exceeds_single_head=merit>baseline)
        output=directory/'industrial_unified_beats_blend_v1.joblib';partial=output.with_suffix('.tmp')
        if merit>baseline:
            try:joblib.dump(payload,partial,compress=3);partial.replace(output)
            finally:partial.unlink(missing_ok=True)
        else:print('NO_SHARED_HEAD_IMPROVEMENT; no duplicate checkpoint saved',flush=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
