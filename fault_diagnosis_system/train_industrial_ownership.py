"""Learn fault direction ownership with independently generated multisource scenes."""
from pathlib import Path
import sys,os,tempfile,json,hashlib
import numpy as np,soundfile as sf,joblib
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from joint_localization import JointSpatialFrontEnd,angle_distance
from train_joint_aircompressor import steer,background,normalize
from train_industrial_adapted import transform
from models.industrial_neural import NeuralIndustrial
from models.industrial_localizer import evidence_features
from config import AIRCOMPRESSOR_DATA_DIR
from models.industrial_adapted import CATEGORIES,SAMPLES

def scene(rng,indexes,case,music=None):
    total=int(rng.integers(1,6))
    fault_count=case%4
    total=max(total,fault_count)
    gaps=48+(360-48*total)*rng.dirichlet(np.full(total,2.))
    angles=((rng.uniform(0,360)+np.r_[0,np.cumsum(gaps[:-1])])%360).tolist()
    rng.shuffle(angles)
    raw=np.zeros((96000,4),np.float32)
    truth=[]
    for i,angle in enumerate(angles):
        is_fault=i<fault_count
        if is_fault or rng.random()<.35:
            name=str(rng.choice(CATEGORIES[1:-1])) if is_fault else 'Healthy'
            index=int(rng.choice(indexes))
            audio,rate=sf.read(AIRCOMPRESSOR_DATA_DIR/name/f'preprocess_Reading{index}.wav',dtype='float32')
            begin=int(rng.integers(len(audio)-SAMPLES+1))
            sound=transform(audio[begin:begin+SAMPLES],rng,int(rng.integers(1,3)))
        elif music:
            track=music[int(rng.integers(len(music)))]
            start=int(rng.integers(len(track)-SAMPLES+1))
            sound=transform(track[start:start+SAMPLES],rng,int(rng.integers(1,3)))
        else:sound=background(rng)
        sound=resample_poly(normalize(sound),3,1)
        gain=.025*10**(rng.uniform(-8,8)/20)
        raw+=gain*steer(sound,angle)
        if rng.random()<.5:
            delayed=np.roll(sound,int(rng.integers(300,2400)))
            raw+=gain*rng.uniform(.05,.2)*steer(delayed,(angle+int(rng.integers(60,170)))%360)
        if is_fault:truth.append(angle)
    raw+=rng.normal(0,.0003,raw.shape).astype(np.float32)
    return raw,truth

def examples(detector,split,number,seed,indexes):
    rng=np.random.default_rng(seed);front=JointSpatialFrontEnd()
    vectors=[];labels=[];cases=[]
    for case in range(number):
        raw,truth=scene(rng,indexes,case)
        candidates=front.separate_evidence(raw,-1,include_residual=True)
        features=evidence_features(detector,raw,candidates)
        begin=len(labels)
        vectors.extend(features)
        labels.extend(int(any(angle_distance(c[0],t)<=20 for t in truth)) for c in candidates)
        cases.append(dict(start=begin,end=len(labels),angles=[c[0] for c in candidates],truth=truth))
        if (case+1)%8==0:print('OWNERSHIP_SCENES',split,case+1,len(labels),flush=True)
    return np.asarray(vectors),np.asarray(labels),cases

def metrics(scores,cases,cutoff):
    result=dict(true_sources=0,tp=0,fp=0,fn=0,scenes=len(cases),exact_scenes=0)
    for case in cases:
        predictions=[angle for angle,p in zip(case['angles'],scores[case['start']:case['end']]) if p>=cutoff]
        remaining=list(case['truth']);tp=fp=0
        for angle in predictions:
            best=min(remaining,key=lambda x:angle_distance(angle,x),default=None)
            if best is not None and angle_distance(angle,best)<=20:tp+=1;remaining.remove(best)
            else:fp+=1
        fn=len(remaining)
        result['true_sources']+=len(case['truth']);result['tp']+=tp;result['fp']+=fp;result['fn']+=fn
        result['exact_scenes']+=fp==0 and fn==0
    return result

def main():
    base=Path(__file__).with_name('models')/'industrial_neural_v1.joblib'
    with tempfile.TemporaryDirectory(prefix='pem-ownership-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        detector=NeuralIndustrial(base)
        train_x,train_y,train_cases=examples(detector,'train',96,44221,np.arange(1,126))
        val_x,val_y,val_cases=examples(detector,'validation',32,66221,np.arange(136,161))
        options=[('forest',ExtraTreesClassifier(n_estimators=192,max_features=.8,min_samples_leaf=3,
                                                class_weight='balanced',n_jobs=3,random_state=33221)),
                 ('linear',make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1200,class_weight='balanced')))]
        best=None
        for name,model in options:
            model.fit(train_x,train_y)
            scores=model.predict_proba(val_x)[:,1]
            for cutoff in np.arange(.2,.851,.05):
                report=metrics(scores,val_cases,cutoff)
                merit=2*report['tp']-2*report['fp']-report['fn']
                if best is None or merit>best[0]:best=(merit,name,model,float(cutoff),report)
        _,name,model,cutoff,validation=best
        print('OWNERSHIP_VALIDATION',json.dumps(dict(model=name,cutoff=cutoff,metrics=validation)),flush=True)
        test_x,test_y,test_cases=examples(detector,'test',48,88221,np.arange(171,226))
        test=metrics(model.predict_proba(test_x)[:,1],test_cases,cutoff)
        print('OWNERSHIP_TEST',json.dumps(test),flush=True)
        payload=dict(schema='acousticeye.direction-ownership.v1',classifier=model,cutoff=cutoff,
                     base_classifier_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
                     validation=validation,test=test,
                     training_fault_counts=[0,1,2,3],training_scene_directions=[1,2,3,4,5],
                     synthetic=True,field_validated=False)
        output=base.with_name('industrial_direction_ownership_v1.joblib');partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
