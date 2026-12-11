"""Train on source-disjoint recordings with randomized acoustic transfer and interference."""
from pathlib import Path
import argparse,hashlib,json,os,tempfile,time
import joblib
import numpy as np
import soundfile as sf
from scipy import signal
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from config import AIRCOMPRESSOR_DATA_DIR
from models.industrial_adapted import acoustic_features,CATEGORIES,FS,SAMPLES
from train_joint_aircompressor import background


def normalize(audio):
    return audio/max(float(np.std(audio)),1e-8)


def transform(audio,rng,severity):
    audio=normalize(audio)
    n=len(audio)
    if severity==0:return audio.astype(np.float32)*.04
    # Coarse random transfer includes speaker and microphone frequency responses.
    anchors=np.r_[0,np.geomspace(60,8000,24)]
    width=9 if severity==1 else 17
    response=rng.normal(0,width,len(anchors))
    response=signal.savgol_filter(response,5,2)
    frequencies=np.fft.rfftfreq(n,1/FS)
    envelope=np.interp(frequencies,anchors,response)
    low=rng.uniform(50,650 if severity>1 else 300)
    high=rng.uniform(2800,7800)
    envelope += -12*np.log10(1+(low/np.maximum(frequencies,1))**4)
    envelope += -12*np.log10(1+(frequencies/high)**6)
    altered=np.fft.irfft(np.fft.rfft(audio)*10**(envelope/20),n=n)
    echo=altered.copy()
    for delay,gain in zip(rng.integers(20,1600,5),rng.uniform(-.45,.55,5)):
        echo[delay:] += gain*altered[:-delay]
    echo=normalize(echo)
    if rng.random()<.4:
        echo=np.tanh(echo*rng.uniform(.6,2))
    noise=background(rng)
    snr=rng.uniform(5,28) if severity>1 else rng.uniform(17,36)
    output=echo+normalize(noise)*10**(-snr/20)
    return (normalize(output)*rng.uniform(.015,.08)).astype(np.float32)


def make_rows(indexes, seed, variants, *, seen=None, split='train', cyclic=False):
    rng=np.random.default_rng(seed)
    x=[];y=[]
    for label,name in enumerate(CATEGORIES[:-1]):
        for index in indexes:
            path=AIRCOMPRESSOR_DATA_DIR/name/f'preprocess_Reading{index}.wav'
            audio,rate=sf.read(path,dtype='float32')
            if rate!=FS or audio.ndim!=1 or len(audio)<SAMPLES:
                raise ValueError(f'Unsupported source recording {path}')
            digest=hashlib.sha256(audio.tobytes()).hexdigest()
            if seen is not None:
                previous=seen.setdefault(digest,split)
                if previous!=split:raise ValueError('Duplicate audio crosses evaluation split')
            for severity in variants:
                if cyclic and severity>0 and rng.random()<.5:
                    start=int(rng.integers(len(audio)))
                    raw=audio[(np.arange(SAMPLES)+start)%len(audio)]
                else:
                    start=int(rng.integers(len(audio)-SAMPLES+1))
                    raw=audio[start:start+SAMPLES]
                window=transform(raw,rng,severity)
                x.append(acoustic_features(window));y.append(label)
            noise=transform(background(rng).astype(np.float32),rng,2)
            x.append(acoustic_features(noise));y.append(len(CATEGORIES)-1)
        print('Features',split,name,len(y),flush=True)
    return np.asarray(x),np.asarray(y)


def measure(scores,truth,threshold,margin):
    rank=np.argsort(scores,axis=1)
    top=rank[:,-1]
    accepted=(scores[np.arange(len(scores)),top]>=threshold)&(
       scores[np.arange(len(scores)),top]-scores[np.arange(len(scores)),rank[:,-2]]>=margin)
    return dict(total=len(top),correct=int(((top==truth)&accepted).sum()),
                wrong=int(((top!=truth)&accepted).sum()),unknown=int((~accepted).sum()),
                confusion=confusion_matrix(truth,np.where(accepted,top,len(CATEGORIES)),
                                          labels=list(range(len(CATEGORIES)+1))).tolist())


def main(output, fine=False, cyclic=False):
    global acoustic_features
    if fine:
        from models.industrial_adapted import fine_features
        acoustic_features=fine_features
    seen={}
    with threadpool_limits(3):
        x,y=make_rows(range(1,126),65217,(0,1,2,2),seen=seen,cyclic=cyclic)
        val_x,val_y=make_rows(range(136,161),87644,(0,1,2),seen=seen,split='validation',cyclic=cyclic)
        model=ExtraTreesClassifier(n_estimators=192,max_features=.65,min_samples_leaf=2,n_jobs=3,
                                   class_weight='balanced',random_state=50018)
        model.fit(x,y)
        scores=model.predict_proba(val_x)
        chosen=None
        for threshold in (.35,.45,.55,.65):
            for margin in (.05,.10,.15):
                quality=measure(scores,val_y,threshold,margin)
                merit=quality['correct']-2*quality['wrong']
                if chosen is None or merit>chosen[0]:
                    chosen=(merit,threshold,margin,quality)
        _,threshold,margin,quality=chosen
        print('VALIDATION',json.dumps(dict(threshold=threshold,margin=margin,metrics=quality)),flush=True)
        test_x,test_y=make_rows(range(171,226),55014,(0,1,2),seen=seen,split='test',cyclic=cyclic)
        final=measure(model.predict_proba(test_x),test_y,threshold,margin)
        print('TEST',json.dumps(final),flush=True)
        payload=dict(schema='acousticeye.industrial-adapted.v2',classes=CATEGORIES,classifier=model,
                     threshold=threshold,margin=margin,validation=quality,test=final,
                     training_split=[1,125],validation_split=[136,160],test_split=[171,225],feature_version=3 if fine else 2,cyclic_windows=cyclic)
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_suffix('.tmp')
        try:
            joblib.dump(payload,temporary,compress=3)
            temporary.replace(output)
        finally:temporary.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('models')/'industrial_adapted_v2.joblib')
    parser.add_argument('--fine-features',action='store_true')
    parser.add_argument('--cyclic-windows',action='store_true')
    args=parser.parse_args()
    main(args.output,args.fine_features,args.cyclic_windows)
