"""Train a general fault TF decoder from labelled mixtures; never use field audio for learning."""
from pathlib import Path
import sys,os,tempfile,json,hashlib,copy,wave,collections
import numpy as np,soundfile as sf,joblib,torch
from torch.utils.data import DataLoader,TensorDataset
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
import torchaudio.compliance.kaldi as kaldi
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bridge'),str(ROOT/'acousticeye/tools')]
from config import AIRCOMPRESSOR_DATA_DIR,MIMII_DG_DATA_DIR
from data.public_background import fetch_public_music
from train_industrial_adapted import transform,normalize
from train_joint_aircompressor import steer
from models.industrial_adapted import CATEGORIES,SAMPLES
from models.industrial_neural import NeuralIndustrial
from models.industrial_mask import FaultMaskDecoder,patches,patch_features,LearnedFaultSpatial
from models.industrial_semantic import choose_semantic_directions
from train_industrial_ownership import metrics
from joint_localization import angle_distance

def source_pools(split,seen):
    config={'train':(range(1,126,3),'00',60,99121),'validation':(range(136,161,5),'01',20,99122),
            'test':(range(171,226,5),'02',40,99123)}
    indexes,section,limit,seed=config[split]
    rng=np.random.default_rng(seed);pool={False:[],True:[]}
    def add(path,fault):
        audio,rate=sf.read(path,dtype='float32')
        if rate!=16000:raise ValueError('Unexpected source sample rate')
        digest=hashlib.sha256(audio.tobytes()).hexdigest()
        if seen.setdefault(digest,split)!=split:raise ValueError('Duplicate source crosses split')
        if audio.ndim==2:audio=audio.mean(axis=1)
        begin=int(rng.integers(len(audio)-SAMPLES+1));pool[fault].append(audio[begin:begin+SAMPLES])
    for name in CATEGORIES[:-1]:
        for index in indexes:add(AIRCOMPRESSOR_DATA_DIR/name/f'preprocess_Reading{index}.wav',name!='Healthy')
    for machine in ('bearing','valve','fan','gearbox'):
        paths=sorted((MIMII_DG_DATA_DIR/machine).rglob(f'section_{section}_*.wav'))
        for fault in (False,True):
            subset=[p for p in paths if ('_anomaly_' in p.name)==fault]
            for i in rng.choice(len(subset),min(limit,len(subset)),replace=False):add(subset[int(i)],fault)
    print('MASK_SOURCE_FILES',split,{str(k):len(v) for k,v in pool.items()},flush=True)
    return pool

def mixture(pool,music,rng,case,spatial=False,return_oracle=False):
    count=max(int(rng.integers(1,6)),case%4);n_faults=case%4
    gaps=48+(360-48*count)*rng.dirichlet(np.full(count,2.))
    angles=((rng.uniform(0,360)+np.r_[0,np.cumsum(gaps[:-1])])%360).tolist();rng.shuffle(angles)
    fault=np.zeros(SAMPLES,np.float32);normal=np.zeros(SAMPLES,np.float32);sources=[];truth=[]
    for i,angle in enumerate(angles):
        positive=i<n_faults
        if positive or rng.random()<.45:
            bank=pool[positive];raw=bank[int(rng.integers(len(bank)))]
        else:
            song=music[int(rng.integers(len(music)))];begin=int(rng.integers(len(song)-SAMPLES+1));raw=song[begin:begin+SAMPLES]
        sound=normalize(transform(raw,rng,int(rng.integers(1,3))))*10**(rng.uniform(-6,6)/20)
        if positive:fault+=sound;truth.append(angle)
        else:normal+=sound
        sources.append((sound,angle))
    normal+=rng.normal(0,.005,SAMPLES).astype(np.float32)
    scale=.04/max(float(np.std(fault+normal)),1e-7)
    fault*=scale;normal*=scale
    if spatial:
        from scipy.signal import resample_poly
        raw=np.zeros((96000,4),np.float32);fault_raw=raw.copy();normal_raw=raw.copy()
        for source_index,(sound,angle) in enumerate(sources):
            up=resample_poly(sound*scale,3,1)
            component=steer(up,angle)
            if rng.random()<.5:
                component+=rng.uniform(.05,.15)*steer(np.roll(up,int(rng.integers(300,1800))),(angle+int(rng.integers(60,170)))%360)
            raw+=component
            if source_index<n_faults:fault_raw+=component
            else:normal_raw+=component
        noise=rng.normal(0,.0003,raw.shape).astype(np.float32)
        raw+=noise;normal_raw+=noise
        if return_oracle:return raw,truth,oracle(resample_poly(fault_raw[:,0],1,3),resample_poly(normal_raw[:,0],1,3))
        return raw,truth
    return (fault+normal).astype(np.float32),fault,normal

def oracle(fault,normal):
    if not np.any(fault):return np.zeros((198,128),np.float32)
    with torch.inference_mode():
        fp=kaldi.fbank(torch.tensor(fault[None])*32768,num_mel_bins=128,sample_frequency=16000,
                       frame_length=25,frame_shift=10,use_log_fbank=False)
        npower=kaldi.fbank(torch.tensor(normal[None])*32768,num_mel_bins=128,sample_frequency=16000,
                       frame_length=25,frame_shift=10,use_log_fbank=False)
        return (fp/(fp+npower).clamp(min=1e-7)).numpy()

def training_rows(encoder,pool,music,number,seed):
    rng=np.random.default_rng(seed);waves=[];targets=[]
    for case in range(number):
        sound,fault,normal=mixture(pool,music,rng,case)
        waves.append(sound);targets.append(oracle(fault,normal))
    labels=patches(np.asarray(targets)).reshape(-1,256)
    features=np.empty((number*96,1032),np.float32)
    for start,tokens,fbank,_ in encoder.token_batches(waves):
        matrix=patch_features(tokens,fbank).reshape(-1,1032)
        features[start*96:start*96+len(matrix)]=matrix
    print('MASK_TRAINING_PATCHES',number,len(labels),flush=True)
    return features,labels

def loss_on(model,x,y):
    total=0.;mse=0.;count=0
    with torch.inference_mode():
        for start in range(0,len(x),512):
            logits=model(torch.from_numpy(x[start:start+512]));target=torch.from_numpy(y[start:start+512])
            total+=float(F.binary_cross_entropy_with_logits(logits,target,reduction='sum'))
            mse+=float(F.mse_loss(torch.sigmoid(logits),target,reduction='sum'));count+=target.numel()
    return dict(bce=total/count,mse=mse/count)

def spatial_cases(localizer,pool,music,count,seed,split):
    rng=np.random.default_rng(seed);cases=[]
    for case in range(count):
        raw,truth=mixture(pool,music,rng,case,spatial=True)
        verdict,a,b,strength=localizer.evidence(raw)
        cases.append(dict(target=a,complement=b,truth=truth,global_fault=verdict['is_fault'],strength=strength))
        if (case+1)%8==0:print('LEARNED_MASK_SPATIAL',split,case+1,flush=True)
    return cases

def spatial_metrics(cases,profile):
    values=[];meta=[]
    for case in cases:
        chosen=choose_semantic_directions(case['target'],case['complement'],profile['beta'],profile['relative'],
                   profile['minimum_contrast']) if case['global_fault'] and case['strength']>=profile['minimum_mask_strength'] else []
        begin=len(values);values.extend(np.ones(len(chosen)))
        meta.append(dict(start=begin,end=len(values),angles=[r['angle'] for r in chosen],truth=case['truth']))
    return metrics(np.asarray(values),meta,.5)

def field_audit(localizer):
    report={}
    paths=[('fault_music',ROOT/'acousticeye/recordings/managed/20261210_214752_893725/raw_context/recent.wav',310),
           ('dual_music',Path('D:/AcousticEye/recordings/managed/20261209_190936_715231/raw_context/recent.wav'),None)]
    for name,path,angle in paths:
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with wave.open(str(path),'rb') as f:
            raw=np.frombuffer(f.readframes(f.getnframes()),'<i2').reshape(-1,4).astype(np.float32)/32768
        c=collections.Counter()
        for start in range(0,len(raw)-96000+1,24000):
            result=localizer.analyze(raw[start:start+96000]);chosen=result['directions']
            c['windows']+=1;c['global_fault_windows']+=result['global_verdict']['is_fault'];c['direction_alarm_windows']+=bool(chosen)
            if angle is not None:
                target=any(angle_distance(row['angle'],angle)<=15 for row in chosen)
                other=any(angle_distance(row['angle'],angle)>15 for row in chosen)
                c['reference_sector_selected']+=target;c['other_sector_selected']+=other;c['exclusive_reference_selected']+=target and not other
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        report[name]=dict(recording_sha256=digest,counts=dict(c),independent_angular_ground_truth=False)
        print('LEARNED_MASK_FIELD',name,json.dumps(report[name]),flush=True)
    return report

def main():
    seen={};torch.manual_seed(44312)
    directory=Path(__file__).with_name('models')
    with tempfile.TemporaryDirectory(prefix='pem-mask-learning-') as temporary,threadpool_limits(3):
        os.environ['NUMBA_CACHE_DIR']=temporary;os.environ['MPLCONFIGDIR']=temporary
        music,manifest=fetch_public_music()
        pools={split:source_pools(split,seen) for split in ('train','validation','test')}
        detector=NeuralIndustrial(directory/'industrial_unified_beats_v1.joblib')
        x,y=training_rows(detector.encoder,pools['train'],music['train'],800,33121)
        vx,vy=training_rows(detector.encoder,pools['validation'],music['validation'],160,33122)
        decoder=FaultMaskDecoder();optimizer=torch.optim.AdamW(decoder.parameters(),lr=.0008,weight_decay=.0001)
        loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=256,shuffle=True,num_workers=0)
        best=None;stale=0
        for epoch in range(18):
            decoder.train()
            for bx,by in loader:
                optimizer.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(decoder(bx),by)
                loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),5);optimizer.step()
            decoder.eval();quality=loss_on(decoder,vx,vy)
            print('MASK_EPOCH',epoch+1,json.dumps(quality),flush=True)
            if best is None or quality['bce']<best[0]-1e-5:best=(quality['bce'],copy.deepcopy(decoder.state_dict()),quality,epoch+1);stale=0
            else:stale+=1
            if stale>=4:break
        decoder.load_state_dict(best[1]);decoder.eval()
        del x,y,vx,vy,loader
        tx,ty=training_rows(detector.encoder,pools['test'],music['test'],240,33123)
        test=loss_on(decoder,tx,ty);del tx,ty
        print('MASK_INDEPENDENT_TEST',json.dumps(test),flush=True)
        detector.payload=dict(detector.payload)
        detector.payload['mask_state']={key:value.cpu().numpy() for key,value in decoder.state_dict().items()}
        initial=dict(beta=0.,relative=.4,minimum_contrast=.01,minimum_mask_strength=0.)
        localizer=LearnedFaultSpatial(detector,initial)
        val_cases=spatial_cases(localizer,pools['validation'],music['validation'],32,44551,'validation')
        selected=None
        for beta in (0,.5,1):
            for relative in (.2,.4,.6,.8):
                for minimum in (.005,.01,.02,.04):
                    for strength in (0.,.3,.5):
                        profile=dict(beta=beta,relative=relative,minimum_contrast=minimum,minimum_mask_strength=strength)
                        quality=spatial_metrics(val_cases,profile)
                        merit=2*quality['tp']-2*quality['fp']-quality['fn']
                        if selected is None or merit>selected[0]:selected=(merit,profile,quality)
        _,profile,spatial_val=selected
        test_cases=spatial_cases(localizer,pools['test'],music['test'],48,44552,'test')
        spatial_test=spatial_metrics(test_cases,profile)
        print('LEARNED_MASK_DIRECTION_TEST',json.dumps(dict(profile=profile,validation=spatial_val,test=spatial_test)),flush=True)
        localizer.profile=profile
        actual=field_audit(localizer)
        detector.payload.update(spatial_profile=profile,mask_validation=best[2],mask_test=test,mask_epoch=best[3],
                 spatial_validation=spatial_val,spatial_test=spatial_test,recording_audit=actual,
                 version='industrial-unified-beats-joint-v1',quality_gate_passed=False,field_accuracy_validated=False,
                 mask_training_scenes=800,mask_training_source_count=[1,2,3,4,5],mask_training_field_recordings=False,
                 public_music=manifest)
        output=directory/'industrial_unified_beats_joint_v1.joblib';partial=output.with_suffix('.tmp')
        try:joblib.dump(detector.payload,partial,compress=3);partial.replace(output)
        finally:partial.unlink(missing_ok=True)
    assert not Path(temporary).exists()

if __name__=='__main__':main()
