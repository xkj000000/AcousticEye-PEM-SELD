"""Train fault presence on real music interference and cross-device industrial sound."""
from pathlib import Path
import sys,os,tempfile,json,hashlib
import numpy as np,joblib,soundfile as sf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from config import AIRCOMPRESSOR_DATA_DIR,MIMII_DG_DATA_DIR
from models.industrial_neural import AudioSetEncoder
from models.industrial_adapted import acoustic_features,SAMPLES,CATEGORIES
from data.public_background import fetch_public_music
from train_industrial_adapted import transform,normalize
from train_joint_aircompressor import background
from train_industrial_binary import probability

def metrics(scores,truth,cutoff):
    positive=scores>=cutoff
    return dict(total=len(truth),tp=int((positive&truth).sum()),fn=int((~positive&truth).sum()),
                fp=int((positive&~truth).sum()),tn=int((~positive&~truth).sum()))

def encode_rows(encoder,split,music,seen,mixed_scenes=False):
    configuration={'train':(range(1,126,3),'00',60,120,12021),
                   'validation':(range(136,161,5),'01',20,60,12022),
                   'test':(range(171,226,5),'02',40,100,12023)}
    indexes,section,limit,negatives,seed=configuration[split]
    rng=np.random.default_rng(seed)
    waves=[];labels=[];source_bank={False:[],True:[]}
    def excerpt(audio):
        begin=int(rng.integers(len(audio)-SAMPLES+1))
        return audio[begin:begin+SAMPLES]
    def add_source(path,fault):
        audio,rate=sf.read(path,dtype='float32')
        if rate!=16000:raise ValueError('Unexpected source sample rate')
        if audio.ndim==2:audio=audio.mean(axis=1)
        digest=hashlib.sha256(audio.tobytes()).hexdigest()
        prior=seen.setdefault(digest,split)
        if prior!=split:raise ValueError('Duplicate crosses evaluation split')
        raw=excerpt(audio)
        source_bank[bool(fault)].append(raw)
        for severity in (0,1):
            waves.append(transform(raw,rng,severity));labels.append(fault)
        song=excerpt(music[int(rng.integers(len(music)))])
        fault_audio=normalize(transform(raw,rng,2))
        song_audio=normalize(transform(song,rng,int(rng.integers(0,3))))
        # Music may be louder than the machine; Healthy+music remains a negative.
        mixed=fault_audio+10**(-rng.uniform(-8,14)/20)*song_audio
        waves.append((normalize(mixed)*.04).astype(np.float32));labels.append(fault)
    for name in CATEGORIES[:-1]:
        for index in indexes:
            add_source(AIRCOMPRESSOR_DATA_DIR/name/f'preprocess_Reading{index}.wav',name!='Healthy')
    for machine in ('bearing','valve','fan','gearbox'):
        paths=sorted((MIMII_DG_DATA_DIR/machine).rglob(f'section_{section}_*.wav'))
        for fault in (False,True):
            pool=[p for p in paths if ('_anomaly_' in p.name)==fault]
            for k in rng.choice(len(pool),min(limit,len(pool)),replace=False):
                add_source(pool[int(k)],fault)
    for song in music:
        for _ in range(6):
            waves.append(transform(excerpt(song),rng,int(rng.integers(0,3))));labels.append(False)
    for _ in range(negatives):
        waves.append(transform(background(rng),rng,1));labels.append(False)
    if mixed_scenes:
        number={'train':600,'validation':200,'test':400}[split]
        for case in range(number):
            total=int(rng.integers(1,6))
            n_faults=int(rng.integers(1,min(3,total)+1)) if case%2 else 0
            mixture=np.zeros(SAMPLES,dtype=np.float32)
            for slot in range(total):
                fault=slot<n_faults
                if fault or rng.random()<.45:
                    bank=source_bank[fault]
                    raw=bank[int(rng.integers(len(bank)))]
                else:
                    raw=excerpt(music[int(rng.integers(len(music)))])
                changed=normalize(transform(raw,rng,int(rng.integers(1,3))))
                mixture+=changed*10**(rng.uniform(-12,12)/20)
            waves.append((normalize(mixture)*.04).astype(np.float32));labels.append(n_faults>0)
        print('MATCHED_MIXTURE_SCENES',split,number,flush=True)
    print('MUSIC_ROBUST_FEATURES',split,len(waves),flush=True)
    neural=encoder.encode(waves)
    hand=np.asarray([acoustic_features(w) for w in waves])
    return np.concatenate((neural,hand),axis=1),np.asarray(labels,dtype=bool)

def main(encoder_kind="panns",mixed_scenes=False):
    seen={}
    with tempfile.TemporaryDirectory(prefix='pem-'+encoder_kind+'-training-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        music,manifest=fetch_public_music()
        if encoder_kind=='beats':
            from models.industrial_beats import BEATsEncoder
            encoder=BEATsEncoder()
        elif encoder_kind=='panns':
            encoder=AudioSetEncoder()
        else:raise ValueError('Unknown encoder')
        x,y=encode_rows(encoder,'train',music['train'],seen,mixed_scenes=mixed_scenes)
        vx,vy=encode_rows(encoder,'validation',music['validation'],seen,mixed_scenes=mixed_scenes)
        models=[]
        for c in (.001,.01,.1):
            models.append((f'linear-{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=1800,class_weight='balanced'))))
        models.append(('forest',ExtraTreesClassifier(n_estimators=256,max_features=.6,min_samples_leaf=3,
                                                     n_jobs=3,class_weight='balanced',random_state=32019)))
        for c in (1,10):
            models.append((f'rbf-{c}',make_pipeline(StandardScaler(),PCA(n_components=128,whiten=True,random_state=4821),
                                                  SVC(C=c,gamma=.01,class_weight='balanced'))))
        best=None
        for name,model in models:
            model.fit(x,y.astype(int));scores=probability(model,vx)
            candidate=None
            for cutoff in np.unique(np.r_[np.linspace(.05,.95,37),np.quantile(scores,np.linspace(.02,.98,49))]):
                report=metrics(scores,vy,cutoff)
                recall=report['tp']/max(1,report['tp']+report['fn'])
                specificity=report['tn']/max(1,report['tn']+report['fp'])
                merit=(min(recall,specificity),recall+specificity)
                if candidate is None or merit>candidate[0]:candidate=(merit,float(cutoff),report)
            print('MUSIC_ROBUST_VALIDATION',name,json.dumps(dict(cutoff=candidate[1],metrics=candidate[2])),flush=True)
            if best is None or candidate[0]>best[0]:best=(candidate[0],name,model,candidate[1],candidate[2])
        _,name,model,cutoff,validation=best
        tx,ty=encode_rows(encoder,'test',music['test'],seen,mixed_scenes=mixed_scenes)
        test=metrics(probability(model,tx),ty,cutoff)
        print('MUSIC_ROBUST_TEST',json.dumps(dict(model=name,cutoff=cutoff,metrics=test)),flush=True)
        if encoder_kind=='beats':
            base=Path(__file__).with_name('models')/('industrial_unified_beats_v2.joblib' if mixed_scenes else 'industrial_unified_beats_v1.joblib')
            payload=dict(schema='acousticeye.industrial-neural.v1',classes=('Healthy','unknown_anomaly'),
                         estimators=[(1.,model)],threshold=.5,margin=0.,encoder='beats',
                         pretrained_sha256='e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c')
        else:
            base=Path(__file__).with_name('models')/'industrial_unified_v1.joblib'
            payload=joblib.load(base)
        payload.update(fault_model=model,fault_threshold=cutoff,binary_validation=validation,binary_test=test,
                       binary_estimator=name,primary_objective='fault_presence_with_real_music',
                       public_music=manifest,training_field_recordings=False,field_accuracy_validated=False,
                       quality_gate_passed=False,test_suite='source-disjoint music and MIMII-DG section split',
                       version=('industrial-unified-beats-v2' if mixed_scenes else 'industrial-unified-beats-v1') if encoder_kind=='beats' else 'industrial-unified-v3',
                       matched_mixture_source_counts=[1,2,3,4,5] if mixed_scenes else None)
        output=base if encoder_kind=='beats' else base.with_name('industrial_unified_v3.joblib');partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
