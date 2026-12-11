"""Offline audit of fault detection and competing spatial candidates; never plays audio."""
from pathlib import Path
import argparse,collections,hashlib,json,os,sys,tempfile,time,wave
import numpy as np
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools'),str(ROOT/'fault_diagnosis_system')]

def run(model_path,recording,target_label,target_angle,tolerance,hop):
    from models.industrial_neural import NeuralIndustrial
    from joint_localization import JointSpatialFrontEnd
    with tempfile.TemporaryDirectory(prefix='pem-industrial-audit-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary
        os.environ['MPLCONFIGDIR']=temporary
        detector=NeuralIndustrial(model_path)
        front=JointSpatialFrontEnd()
        before=hashlib.sha256(recording.read_bytes()).hexdigest()
        with wave.open(str(recording),'rb') as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(48000,4,2):
                raise ValueError('Need native four-channel PCM16 48 kHz')
            data=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,4).astype(np.float32)/32768
        counts=collections.Counter();labels=collections.Counter();margins=[];ranks=[];rows=[]
        for start in range(0,len(data)-96000+1,round(hop*48000)):
            raw=data[start:start+96000]
            candidates=front.separate_evidence(raw,-1)
            waves=[resample_poly(raw[:,0],1,3)]+[resample_poly(c[2],1,3) for c in candidates]
            estimates=detector.estimate(waves)
            probabilities=estimates['classes']
            results=[detector.verdict_from_scores(p,fault_score=float(f))
                     for p,f in zip(probabilities,estimates['fault'])]
            global_result=results[0]
            counts['windows']+=1
            counts['global_fault_windows']+=global_result['is_fault']
            counts['global_target_label_windows']+=global_result['label']==target_label
            target=[];other=[]
            for (angle,share,_),result,p in zip(candidates,results[1:],probabilities[1:]):
                is_target=target_angle is not None and abs((angle-target_angle+180)%360-180)<=tolerance
                side='reference_sector' if is_target else 'other_sector'
                labels[(side,result['label'])]+=1
                compared_score=float(p[detector.classes.index(target_label)]) if target_label in detector.classes else result['details']['fault_score']
                (target if is_target else other).append((angle,share,result,compared_score))
            counts['reference_sector_fault_windows']+=any(c[2]['is_fault'] for c in target)
            counts['reference_sector_target_windows']+=any(c[2]['label']==target_label for c in target)
            counts['other_sector_fault_windows']+=any(c[2]['is_fault'] for c in other)
            counts['exclusive_reference_fault_windows']+=any(c[2]['is_fault'] for c in target) and not any(c[2]['is_fault'] for c in other)
            if target and other:
                t=max(c[3] for c in target);o=max(c[3] for c in other)
                margins.append(t-o);ranks.append(t>o)
            if candidates:
                best=max(zip(candidates,results[1:]),key=lambda pair:pair[1]['details']['fault_score'])
                if target_angle is not None:
                    counts['highest_fault_score_in_reference_sector']+=abs((best[0][0]-target_angle+180)%360-180)<=tolerance
            if counts['windows']%20==0:print('AUDIT_PROGRESS',dict(counts),flush=True)
        assert hashlib.sha256(recording.read_bytes()).hexdigest()==before
        report=dict(model=str(model_path),recording_sha256=before,hop_seconds=hop,counts=dict(counts),
            candidate_labels={f'{a}/{b}':v for (a,b),v in labels.items()},
            reference_target_score_ranks=int(sum(ranks)),comparable_windows=len(ranks),
            reference_target_score_margin_quantiles=np.quantile(margins,[0,.25,.5,.75,1]).tolist() if margins else [],
            requested_type_available=target_label in detector.classes,
            score_compared=target_label if target_label in detector.classes else 'fault_presence',
            angular_reference_is_independent_ground_truth=False,
            warning='Overlapping windows of one known mixed scene; reference sector is approximate and is not field accuracy.')
        print('RECORDING_AUDIT',json.dumps(report),flush=True)
    assert not Path(temporary).exists()
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--target-label',default='Bearing')
    parser.add_argument('--target-angle',type=float)
    parser.add_argument('--tolerance',type=float,default=15)
    parser.add_argument('--hop',type=float,default=.5)
    args=parser.parse_args()
    run(args.model,args.recording,args.target_label,args.target_angle,args.tolerance,args.hop)
