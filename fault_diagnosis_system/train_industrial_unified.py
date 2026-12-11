"""Train one cross-device industrial head with section-disjoint evaluation."""
from pathlib import Path
import os,tempfile,json,hashlib,re,argparse
import numpy as np,soundfile as sf,joblib
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import train_industrial_adapted as adapted
from train_industrial_neural import rows as compressor_rows
from models.industrial_neural import AudioSetEncoder
from models.industrial_adapted import CATEGORIES,acoustic_features,FS,SAMPLES
from config import MIMII_DG_DATA_DIR

CLASSES=(*CATEGORIES,'Valve_Fault','Fan_Fault','Gearbox_Fault')
MACHINE_LABELS={'bearing':'Bearing','valve':'Valve_Fault','fan':'Fan_Fault','gearbox':'Gearbox_Fault'}

def rows(encoder,split,seen,counts):
    configuration={'train':(range(1,126),65217,(0,1,2,2),'00',60),
                   'validation':(range(136,161),87644,(0,1,2),'01',20),
                   'test':(range(171,226),55014,(0,1,2),'02',40)}
    indexes,seed,variants,section,limit=configuration[split]
    x,y=compressor_rows(encoder,indexes,seed,variants,seen,split)
    rng=np.random.default_rng(seed+20000)
    waves=[];hand=[];labels=[]
    for machine,label in MACHINE_LABELS.items():
        files=sorted((MIMII_DG_DATA_DIR/machine).rglob(f'section_{section}_*.wav'))
        for abnormal in (False,True):
            subset=[p for p in files if ('_anomaly_' in p.name)==abnormal]
            # Use every physical recording at most once; all sections remain disjoint.
            chosen=rng.choice(len(subset),min(limit,len(subset)),replace=False)
            for key in chosen:
                path=subset[int(key)]
                audio,rate=sf.read(path,dtype='float32')
                if rate!=FS:raise ValueError(f'Unexpected sample rate: {path}')
                if audio.ndim==2:audio=audio.mean(axis=1)
                digest=hashlib.sha256(audio.tobytes()).hexdigest()
                prior=seen.setdefault(digest,split)
                if prior!=split:raise ValueError('Duplicate crosses evaluation split')
                start=int(rng.integers(len(audio)-SAMPLES+1))
                raw=audio[start:start+SAMPLES]
                target=CLASSES.index(label if abnormal else 'Healthy')
                for severity in (0,1,2):
                    window=adapted.transform(raw,rng,severity)
                    waves.append(window);hand.append(acoustic_features(window));labels.append(target)
            counts[f'{split}/{machine}/'+('fault' if abnormal else 'normal')]=len(chosen)
        print('DEVICE_FEATURES',split,machine,len(labels),flush=True)
    neural=encoder.encode(waves)
    return np.concatenate((x,np.concatenate((neural,np.asarray(hand)),axis=1))),np.r_[y,labels]

def quality(scores,truth,threshold,margin):
    top=np.argmax(scores,axis=1)
    second=np.partition(scores,-2,axis=1)[:,-2]
    accepted=(scores.max(axis=1)>=threshold)&(scores.max(axis=1)-second>=margin)
    return dict(total=len(truth),correct=int(((top==truth)&accepted).sum()),
                wrong=int(((top!=truth)&accepted).sum()),unknown=int((~accepted).sum()),
                confusion=confusion_matrix(truth,np.where(accepted,top,len(CLASSES)),
                                          labels=range(len(CLASSES)+1)).tolist())

def binary_quality(probabilities,truth,threshold):
    fault=~np.isin(truth,[CLASSES.index('Healthy'),CLASSES.index('Other')])
    positive=probabilities>=threshold
    return dict(total=len(truth),tp=int((positive&fault).sum()),fp=int((positive&~fault).sum()),
                fn=int((~positive&fault).sum()),tn=int((~positive&~fault).sum()))

def main(output):
    seen={};counts={}
    with tempfile.TemporaryDirectory(prefix='pem-unified-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary
        os.environ['MPLCONFIGDIR']=temporary
        encoder=AudioSetEncoder()
        train_x,train_y=rows(encoder,'train',seen,counts)
        val_x,val_y=rows(encoder,'validation',seen,counts)
        options=[]
        for c in (.01,.1,1,10):
            estimator=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,class_weight='balanced'))
            estimator.fit(train_x,train_y)
            options.append((f'linear-{c}',estimator,estimator.predict_proba(val_x)))
        forest=ExtraTreesClassifier(n_estimators=256,max_features=.5,min_samples_leaf=2,n_jobs=3,
                                   class_weight='balanced',random_state=50018)
        forest.fit(train_x,train_y)
        options.append(('forest',forest,forest.predict_proba(val_x)))
        candidates=[(name,[(1.,model)],scores) for name,model,scores in options]
        for name,model,scores in options[:-1]:
            for alpha in (.25,.5,.75):
                candidates.append((name+f'+forest-{alpha}',[(alpha,model),(1-alpha,forest)],
                                  alpha*scores+(1-alpha)*options[-1][2]))
        best=None
        for name,estimators,scores in candidates:
            for threshold in (.35,.45,.55,.65):
                for margin in (.05,.1,.15):
                    report=quality(scores,val_y,threshold,margin)
                    merit=report['correct']-2*report['wrong']
                    if best is None or merit>best[0]:
                        best=(merit,name,estimators,scores,threshold,margin,report)
        _,name,estimators,val_scores,threshold,margin,validation=best
        fault_columns=[i for i,v in enumerate(CLASSES) if v not in ('Healthy','Other')]
        probabilities=val_scores[:,fault_columns].sum(axis=1)
        binary_best=None
        for cutoff in np.arange(.3,.951,.025):
            report=binary_quality(probabilities,val_y,cutoff)
            merit=report['tp']-3*report['fp']-report['fn']
            if binary_best is None or merit>binary_best[0]:
                binary_best=(merit,float(cutoff),report)
        _,fault_threshold,binary_val=binary_best
        print('VALIDATION',json.dumps(dict(estimator=name,threshold=threshold,margin=margin,
              multiclass=validation,fault_threshold=fault_threshold,binary=binary_val)),flush=True)
        test_x,test_y=rows(encoder,'test',seen,counts)
        test_scores=sum(weight*model.predict_proba(test_x) for weight,model in estimators)
        test=quality(test_scores,test_y,threshold,margin)
        binary_test=binary_quality(test_scores[:,fault_columns].sum(axis=1),test_y,fault_threshold)
        print('TEST',json.dumps(dict(multiclass=test,binary=binary_test)),flush=True)
        payload=dict(schema='acousticeye.industrial-neural.v1',classes=CLASSES,estimators=estimators,
                     threshold=threshold,margin=margin,fault_threshold=fault_threshold,
                     validation=validation,test=test,binary_validation=binary_val,binary_test=binary_test,
                     estimator=name,source_counts=counts,compressor_splits=[[1,125],[136,160],[171,225]],
                     mimii_dg_sections=dict(train='00',validation='01',test='02'),
                     pretrained='Cnn14_mAP=0.431.pth',training_field_recordings=False,
                     field_accuracy_validated=False)
        partial=output.with_suffix('.tmp')
        try:
            joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('models')/'industrial_unified_v1.joblib')
    main(parser.parse_args().output)
