"""Learn normal acoustics only; reserve every anomaly file for evaluation."""
from pathlib import Path
import sys,os,tempfile,hashlib,json
import numpy as np,soundfile as sf,joblib
from scipy.signal import resample_poly
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from config import AIRCOMPRESSOR_DATA_DIR,MIMII_DG_DATA_DIR
from models.industrial_neural import AudioSetEncoder
from models.industrial_adapted import acoustic_features,FS,SAMPLES,CATEGORIES
from models.industrial_novelty import NormalMemory
from train_industrial_adapted import transform
from train_joint_aircompressor import background

def encode(encoder,paths,rng,seen,split,variants):
    waves=[];hand=[]
    for path in paths:
        audio,rate=sf.read(path,dtype='float32')
        if rate!=FS:raise ValueError('Unexpected sample rate')
        if audio.ndim==2:audio=audio.mean(axis=1)
        digest=hashlib.sha256(audio.tobytes()).hexdigest()
        previous=seen.setdefault(digest,split)
        if previous!=split:raise ValueError('Duplicate crosses independent split')
        begin=int(rng.integers(len(audio)-SAMPLES+1))
        for severity in variants:
            w=transform(audio[begin:begin+SAMPLES],rng,severity)
            waves.append(w);hand.append(acoustic_features(w))
    print('NORMAL_MEMORY_FEATURES',split,len(waves),flush=True)
    return np.concatenate((encoder.encode(waves),np.asarray(hand)),axis=1)

def encode_background(encoder,seed,count):
    rng=np.random.default_rng(seed)
    waves=[transform(background(rng),rng,1) for _ in range(count)]
    return np.concatenate((encoder.encode(waves),np.asarray([acoustic_features(w) for w in waves])),axis=1)

def main():
    files={key:[] for key in ('train','validation','normal_test','fault_test')}
    for split,ids in [('train',range(1,126)),('validation',range(136,161)),('normal_test',range(171,226))]:
        files[split].extend(AIRCOMPRESSOR_DATA_DIR/'Healthy'/f'preprocess_Reading{i}.wav' for i in ids)
    for label in CATEGORIES:
        if label in ('Healthy','Other'):continue
        files['fault_test'].extend(AIRCOMPRESSOR_DATA_DIR/label/f'preprocess_Reading{i}.wav' for i in range(171,226,5))
    rng=np.random.default_rng(772233)
    for machine in ('bearing','valve','fan','gearbox'):
        for section in ('00','01','02'):
            candidates=sorted((MIMII_DG_DATA_DIR/machine).rglob(f'section_{section}_*.wav'))
            normal=[p for p in candidates if '_normal_' in p.name and '_train_' in p.name]
            abnormal=[p for p in candidates if '_anomaly_' in p.name]
            rng.shuffle(normal);rng.shuffle(abnormal)
            files['train'].extend(normal[:70])
            files['validation'].extend(normal[70:90])
            files['normal_test'].extend(normal[90:130])
            files['fault_test'].extend(abnormal[:30])
    seen={}
    with tempfile.TemporaryDirectory(prefix='pem-normal-learning-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        encoder=AudioSetEncoder()
        train_x=encode(encoder,files['train'],np.random.default_rng(8021),seen,'train',(0,1))
        val_x=encode(encoder,files['validation'],np.random.default_rng(8022),seen,'validation',(0,1))
        train_x=np.concatenate((train_x,encode_background(encoder,9081,500)))
        val_x=np.concatenate((val_x,encode_background(encoder,9082,100)))
        projection=make_pipeline(StandardScaler(),PCA(n_components=64,whiten=True,random_state=4821))
        reference=projection.fit_transform(train_x)
        neighbors=NearestNeighbors(n_neighbors=6,n_jobs=2).fit(reference)
        density=neighbors.kneighbors(reference)[0][:,1:].mean(axis=1)
        payload=dict(schema='acousticeye.normal-memory.v1',projection=projection,reference=reference,
                     density=density,training_fault_samples=0,training_field_recordings=False,
                     split_counts={key:len(value) for key,value in files.items()},
                     interpretation='Anomaly relative to learned normal references; does not prove a mechanical fault.')
        memory=NormalMemory(payload)
        val_scores=memory.scores(val_x)
        threshold=float(np.quantile(val_scores,.995))
        payload['threshold']=threshold
        print('NORMAL_ONLY_VALIDATION',dict(total=len(val_scores),false_alarms=int((val_scores>=threshold).sum()),
                                          threshold=threshold),flush=True)
        normal=memory.scores(encode(encoder,files['normal_test'],np.random.default_rng(8023),seen,'normal_test',(0,1,2)))
        normal=np.r_[normal,memory.scores(encode_background(encoder,9083,200))]
        faults=memory.scores(encode(encoder,files['fault_test'],np.random.default_rng(8024),seen,'fault_test',(0,1,2)))
        report=dict(normal_total=len(normal),fault_total=len(faults),tp=int((faults>=threshold).sum()),
                    fn=int((faults<threshold).sum()),fp=int((normal>=threshold).sum()),tn=int((normal<threshold).sum()),
                    auc=float(roc_auc_score(np.r_[np.zeros(len(normal)),np.ones(len(faults))],np.r_[normal,faults])))
        payload['test']=report
        print('NORMAL_ONLY_TEST',json.dumps(report),flush=True)
        output=Path(__file__).with_name('models')/'industrial_normal_memory_v1.joblib'
        partial=output.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
