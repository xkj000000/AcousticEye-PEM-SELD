"""Train a shared AudioSet representation; no field recording enters training."""
from pathlib import Path
import argparse,os,tempfile,json,time
import numpy as np,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import train_industrial_adapted as adapted
from models.industrial_neural import AudioSetEncoder
from models.industrial_adapted import acoustic_features,CATEGORIES

def rows(encoder,indexes,seed,variants,seen,split):
    waves=[]
    def collect(audio):
        waves.append(audio)
        return acoustic_features(audio)
    previous=adapted.acoustic_features
    adapted.acoustic_features=collect
    try:
        hand,truth=adapted.make_rows(indexes,seed,variants,seen=seen,split=split,cyclic=True)
    finally:
        adapted.acoustic_features=previous
    neural=encoder.encode(waves)
    return np.concatenate((neural,hand),axis=1),truth

def main(output,stride):
    seen={}
    with tempfile.TemporaryDirectory(prefix='pem-neural-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary
        os.environ['MPLCONFIGDIR']=temporary
        encoder=AudioSetEncoder()
        train_x,train_y=rows(encoder,range(1,126,stride),65217,(0,1,2,2),seen,'train')
        val_x,val_y=rows(encoder,range(136,161,stride),87644,(0,1,2),seen,'validation')
        options=[]
        for c in (.01,.1,1,10):
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1600,class_weight='balanced'))
            model.fit(train_x,train_y)
            options.append((f'logistic-{c}',model,model.predict_proba(val_x)))
        forest=ExtraTreesClassifier(n_estimators=256,max_features=.5,min_samples_leaf=2,n_jobs=3,
                                   class_weight='balanced',random_state=50018)
        forest.fit(train_x,train_y)
        options.append(('forest',forest,forest.predict_proba(val_x)))
        candidates=[]
        for name,model,scores in options:
            candidates.append((name,[(1.,model)],scores))
        for name,model,scores in options[:-1]:
            for alpha in (.25,.5,.75):
                candidates.append((name+f'+forest-{alpha}',[(alpha,model),(1-alpha,forest)],
                                   alpha*scores+(1-alpha)*options[-1][2]))
        best=None
        for name,estimators,scores in candidates:
            for threshold in (.35,.45,.55,.65):
                for margin in (.05,.10,.15):
                    quality=adapted.measure(scores,val_y,threshold,margin)
                    merit=quality['correct']-2*quality['wrong']
                    if best is None or merit>best[0]:
                        best=(merit,name,estimators,threshold,margin,quality)
        _,name,estimators,threshold,margin,validation=best
        print('VALIDATION',json.dumps(dict(estimator=name,threshold=threshold,margin=margin,metrics=validation)),flush=True)
        test_x,test_y=rows(encoder,range(171,226,stride),55014,(0,1,2),seen,'test')
        test_scores=sum(weight*model.predict_proba(test_x) for weight,model in estimators)
        test=adapted.measure(test_scores,test_y,threshold,margin)
        print('TEST',json.dumps(test),flush=True)
        payload=dict(schema='acousticeye.industrial-neural.v1',classes=CATEGORIES,estimators=estimators,
                     threshold=threshold,margin=margin,validation=validation,test=test,estimator=name,
                     training_split=[1,125],validation_split=[136,160],test_split=[171,225],stride=stride,
                     pretrained='Cnn14_mAP=0.431.pth',training_field_recordings=False)
        partial=output.with_suffix('.tmp')
        try:
            joblib.dump(payload,partial,compress=3)
            partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('models')/'industrial_neural_v1.joblib')
    parser.add_argument('--stride',type=int,default=1)
    args=parser.parse_args()
    main(args.output,args.stride)
