"""Audit fault-first directional inference on a saved recording, without any audio device."""
from pathlib import Path
import argparse,collections,hashlib,json,os,sys,tempfile,wave
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools'),str(ROOT/'fault_diagnosis_system')]
from joint_localization import angle_distance

def run(joint,recording,reference_angle=None,expect_normal=False):
    digest=hashlib.sha256(recording.read_bytes()).hexdigest()
    with wave.open(str(recording),'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(48000,4,2):raise ValueError('Expected native four-microphone PCM')
        audio=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,4).astype(np.float32)/32768
    counts=collections.Counter()
    for start in range(0,len(audio)-96000+1,24000):
        result=joint.analyze(audio[start:start+96000])
        chosen=[row for row in result['directions'] if row['is_fault']]
        counts['windows']+=1
        counts['global_fault_windows']+=result['global_verdict']['is_fault']
        counts['direction_fault_windows']+=bool(chosen)
        counts['multiple_fault_directions_windows']+=len(chosen)>1
        if reference_angle is not None:
            correct=[row for row in chosen if angle_distance(row['angle'],reference_angle)<=15]
            other=[row for row in chosen if angle_distance(row['angle'],reference_angle)>15]
            counts['reference_sector_selected']+=bool(correct)
            counts['other_sector_selected']+=bool(other)
            counts['exclusive_reference_selected']+=bool(correct) and not other
        if expect_normal:counts['false_direction_alarm_windows']+=bool(chosen)
        if counts['windows']%20==0:print('FAULT_FIRST_RECORDING_PROGRESS',dict(counts),flush=True)
    assert hashlib.sha256(recording.read_bytes()).hexdigest()==digest
    report=dict(recording_sha256=digest,counts=dict(counts),reference_angle=reference_angle,
                independent_angular_ground_truth=False,expected_normal=expect_normal,
                warning='One recording, overlapping windows; reference direction is approximate and not field accuracy.')
    print('FAULT_FIRST_RECORDING',json.dumps(report),flush=True)
    return report

def main(model_path,calibration_path,recording,angle,normal):
    from models.industrial_neural import NeuralIndustrial
    from models.industrial_joint import JointFaultEvidence
    with tempfile.TemporaryDirectory(prefix='pem-joint-recording-audit-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        model=NeuralIndustrial(model_path)
        run(JointFaultEvidence(model,calibration_path),recording,angle,normal)
    assert not Path(temporary).exists()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path);parser.add_argument('calibration',type=Path);parser.add_argument('recording',type=Path)
    parser.add_argument('--reference-angle',type=float);parser.add_argument('--expect-normal',action='store_true')
    args=parser.parse_args()
    main(args.model,args.calibration,args.recording,args.reference_angle,args.expect_normal)
