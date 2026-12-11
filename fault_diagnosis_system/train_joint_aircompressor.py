"""Fit the AirCompressor model on spatially extracted signals and background sounds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import AIRCOMPRESSOR_DATA_DIR
from models.robust_aircompressor import CLASSES, FS, SAMPLES, SCHEMA, RobustAirCompressor, features
from train_robust_aircompressor import transfer
import preprocess

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'bridge'), str(PROJECT / 'acousticeye/tools')]
from joint_localization import JointSpatialFrontEnd, POSITIONS, angle_distance

CATEGORIES = (*CLASSES, 'Other')


def normalize(audio):
    return audio / max(np.sqrt(np.mean(audio**2)),1e-8)


def background(rng):
    time = np.arange(SAMPLES)/FS
    frequencies = rng.uniform(90, 2400, int(rng.integers(3,12)))
    chords = sum(rng.uniform(.1,1)*np.sin(2*np.pi*f*time+rng.uniform(0,6.3)) *
                 (.25+.75*np.sin(np.pi*rng.uniform(.3,5)*time+rng.uniform(0,4))**2)
                 for f in frequencies)
    noise = signal.lfilter([1],[1,-rng.uniform(.4,.96)],rng.normal(size=SAMPLES))
    variant = rng.random()
    if variant < .39:
        return normalize(chords + rng.uniform(0,.006)*normalize(noise))
    if variant < .58:
        chords *= rng.uniform(0,.3)
    return normalize(chords + rng.uniform(.01,.75)*normalize(noise))


def steer(audio, angle):
    delay = -POSITIONS @ [np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))] / 343
    freq = np.fft.rfftfreq(len(audio),1/48000)
    return np.fft.irfft(np.fft.rfft(audio)[:,None]*np.exp(-2j*np.pi*freq[:,None]*delay[None,:]),
                        n=len(audio),axis=0).astype(np.float32)


def scene(front, clean, noise, rng):
    source = int(rng.integers(360))
    other = (source+int(rng.integers(65,156)))%360
    if rng.random() < .5:
        other = (2*source-other)%360
    fault = signal.resample_poly(normalize(clean),3,1)
    noise = signal.resample_poly(normalize(noise),3,1)
    raw = .025*(steer(fault,source) + 10**(rng.uniform(-6,9)/20)*steer(noise,other))
    rows = front.separate_evidence(raw,2)
    for true in (source,other):
        best = min(rows,key=lambda r:angle_distance(r[0],true),default=None)
        yield (signal.resample_poly(best[2],1,3) if best is not None and angle_distance(best[0],true)<=20 else None)


def examples(root, indexes, rng, *, augmented):
    front = JointSpatialFrontEnd()
    vectors, labels = [], []
    for category, name in enumerate(CLASSES):
        for index in indexes:
            path = root / name / f'preprocess_Reading{index}.wav'
            audio,_ = preprocess.load_audio(path)
            if len(audio)<SAMPLES:
                raise ValueError(f'Recording shorter than 2 seconds: {path}')
            begin = int(rng.integers(len(audio)-SAMPLES+1))
            clean = audio[begin:begin+SAMPLES]
            altered = transfer(clean,'train',rng)
            noise = background(rng)
            spatial = list(scene(front,altered,noise,rng))
            if augmented:
                vectors.extend([features(clean),features(altered),features(noise)])
                labels.extend([category,category,len(CLASSES)])
            for located,label in zip(spatial,(category,len(CLASSES))):
                if located is not None:
                    vectors.append(features(located))
                    labels.append(label)
        print('Prepared',name,len(labels),flush=True)
    return np.asarray(vectors),np.asarray(labels)


def train(data, output):
    with threadpool_limits(limits=2):
        train_x, train_y = examples(data,range(1,126,5),np.random.default_rng(40204),augmented=True)
        transform = StandardScaler().fit(train_x)
        model = LogisticRegression(C=.5,max_iter=650).fit(transform.transform(train_x),train_y)
        if tuple(model.classes_) != tuple(range(len(CATEGORIES))):
            raise ValueError('Missing model class')
        ready = dict(schema=SCHEMA,classes=CATEGORIES,mean=transform.mean_.tolist(),
                     scale=transform.scale_.tolist(),weight=model.coef_.tolist(),bias=model.intercept_.tolist())
        validation_x, validation_y = examples(data,range(136,161,6),np.random.default_rng(80541),augmented=False)
        predicted = model.predict(transform.transform(validation_x))
        background_mask = validation_y==len(CLASSES)
        background_exact = float(np.mean(predicted[background_mask]==len(CLASSES)))
        if background_exact < .8:
            raise ValueError(f'Background validation did not pass: {background_exact:.3f}')
        output.parent.mkdir(parents=True,exist_ok=True)
        stage = output.with_suffix('.tmp')
        try:
            stage.write_text(json.dumps(ready,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
            stage.replace(output)
        finally:
            stage.unlink(missing_ok=True)
        test_x,test_y = examples(data,(171,182,193,204,215,225),np.random.default_rng(98175),augmented=False)
        result = RobustAirCompressor(output).scores(test_x)
        winner = result.argmax(axis=1)
        accepted = (result.max(axis=1)>=.60) & (np.diff(np.sort(result,axis=1)[:,-2:],axis=1)[:,0]>=.25)
        print('Unseen recording estimates:',len(result), 'correct accepted:',int(((winner==test_y)&accepted).sum()),
              'background:',int((test_y==len(CLASSES)).sum()), 'background classified as a fault:',
              int(((test_y==len(CLASSES))&accepted&(winner>0)&(winner<len(CLASSES))).sum()),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=AIRCOMPRESSOR_DATA_DIR)
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('models')/'aircompressor_joint_v1.json')
    args = parser.parse_args()
    train(args.data,args.output)
