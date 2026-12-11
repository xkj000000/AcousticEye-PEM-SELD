"""Controlled moving-source audit; no playback, capture or board connection."""
from pathlib import Path
import os,sys,tempfile,json,collections
import numpy as np,soundfile as sf,joblib
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from models.industrial_neural import NeuralIndustrial
from models.industrial_mask import LearnedFaultSpatial
from models.industrial_semantic import choose_semantic_directions
from train_industrial_mask import oracle
from train_joint_aircompressor import steer,normalize
from joint_localization import POSITIONS,angle_distance
from config import AIRCOMPRESSOR_DATA_DIR
from models.industrial_adapted import CATEGORIES

def moving_steer(audio,angles):
    radians=np.deg2rad(angles)
    unit=np.column_stack((np.cos(radians),np.sin(radians)))
    delays=-unit@POSITIONS.T/343
    samples=np.arange(len(audio))
    return np.column_stack([np.interp(samples-delays[:,m]*48000,samples,audio,left=0,right=0) for m in range(4)]).astype(np.float32)

def main():
    path=Path(__file__).with_name('models')/'industrial_unified_beats_joint_v3.joblib'
    with tempfile.TemporaryDirectory(prefix='pem-motion-audit-') as temporary,threadpool_limits(2):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        detector=NeuralIndustrial(path);localizer=LearnedFaultSpatial(detector)
        rng=np.random.default_rng(812190)
        t=np.arange(96000)/48000
        tone=np.sin(2*np.pi*900*t).astype(np.float32)
        check=moving_steer(tone,np.full(len(tone),48.))
        expected=steer(tone,48)
        assert np.sqrt(np.mean((check[100:-100]-expected[100:-100])**2))<.01
        background_path=Path('D:/AcousticEye/recordings/managed/20261209_190936_715231/raw_context/recent.wav')
        music,rate=sf.read(background_path,dtype='float32')
        if music.ndim==2:music=music[:,0]
        summaries={};cases=[]
        for case in range(14):
            active=case<12;speed=(0.,30.,60.,-60.)[case%4]
            mode='sensor_rotation' if case%2 else 'fault_source_motion'
            final=float(rng.uniform(0,360));theta=final-speed*(2-t)
            index=171+(case*4)%55
            label=CATEGORIES[1+case%7] if active else 'Healthy'
            audio,fs=sf.read(AIRCOMPRESSOR_DATA_DIR/label/f'preprocess_Reading{index}.wav',dtype='float32')
            start=int(rng.integers(len(audio)-32000+1));fault=resample_poly(normalize(audio[start:start+32000]),3,1)
            healthy,_=sf.read(AIRCOMPRESSOR_DATA_DIR/'Healthy'/f'preprocess_Reading{225-case}.wav',dtype='float32')
            start=int(rng.integers(len(healthy)-32000+1));healthy=resample_poly(normalize(healthy[start:start+32000]),3,1)
            begin=int(rng.integers(len(music)-96000+1));song=normalize(music[begin:begin+96000])
            current=theta if mode=='sensor_rotation' else np.full(len(t),final)
            primary=.025*moving_steer(fault,theta)
            others=.018*moving_steer(healthy,current+100)+.018*moving_steer(song,current+230)
            raw=primary+others
            known=oracle(resample_poly(primary[:,0],1,3),resample_poly(others[:,0],1,3)) if active else np.zeros((198,128),np.float32)
            verdict,predicted=localizer.semantic_features(raw)
            profile=localizer.profile;floor=profile.get('mask_floor',0.)
            predicted=np.clip((predicted-floor)/(1-floor),0,1)**profile.get('mask_power',1.)
            row=dict(case=case,fault_active=active,speed_deg_per_second=speed,mode=mode,target_angle=final,predictions={})
            for kind,mask,gate,beta in [('learned',predicted,verdict['is_fault'],profile['beta']),
                                       ('oracle',known,active,.5)]:
                for window in (None,.3):
                    a,b=localizer.capon.response(raw,mask,recent_seconds=window)
                    chosen=choose_semantic_directions(a,b,beta,profile['relative'],profile['minimum_contrast']) if gate else []
                    key=kind+('/whole_2s' if window is None else '/recent_0.3s')
                    c=summaries.setdefault(key,collections.Counter())
                    c['positive_cases']+=active;c['normal_cases']+=not active
                    distances=[angle_distance(r['angle'],final) for r in chosen]
                    detected=active and any(d<=15 for d in distances)
                    c['detected_fault_directions']+=detected;c['missed_fault_directions']+=active and not detected
                    c['extra_direction_alarms']+=sum(d>15 for d in distances) if active else len(chosen)
                    row['predictions'][key]=dict(angles=[r['angle'] for r in chosen],nearest_error=min(distances) if active and distances else None)
            cases.append(row)
        report=dict(synthetic_control=True,rendering='anechoic moving fractional delay; not field accuracy',
                    parameter_selection='profiles fixed from prior independent static validation',
                    summaries={k:dict(v) for k,v in summaries.items()},cases=cases,
                    source_ids_held_out_from_training=True,playback_or_capture=False)
        print('MOVING_SOURCE_AUDIT',json.dumps(report),flush=True)
        payload=joblib.load(path);payload['motion_audit']=report
        partial=path.with_suffix('.tmp')
        try:joblib.dump(payload,partial,compress=3);partial.replace(path)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()
if __name__=='__main__':main()
