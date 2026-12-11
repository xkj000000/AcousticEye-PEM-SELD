"""Capture-clock SRP track association and independent bounded GCC diagnostics.

ODAS remains the primary localizer. GCC peaks in a mixture are diagnostic
candidates, not six independent measurements of a known individual source.
"""
from bisect import bisect_right
import itertools
import json
from pathlib import Path
import threading
import numpy as np

FS=48000
POSITIONS=np.array([[.025,0],[-.025,0],[0,.025],[0,-.025]])
CHANNELS=('right','left','front','rear')


def distance(a,b):return abs((a-b+180)%360-180)


class TrackHistory:
    def __init__(self,seconds=120):
        self.limit=round(seconds*FS);self.samples=[];self.frames=[];self.head=0
        self.last_measurement={}
        self.lock=threading.RLock()

    def add(self,outputs):
        grouped={}
        for key,audio,info in outputs:
            start=info['sample'];row=grouped.setdefault(start,dict(end=start,sources=[]))
            row['end']=max(row['end'],start+len(audio))
            row['sources'].append(dict(info,track_id=key))
        with self.lock:
            for sample,row in sorted(grouped.items()):
                if self.samples and sample<=self.samples[-1]:raise ValueError('SRP history must advance on the capture clock')
                for source in row['sources']:
                    key=source['native_source_id']
                    if not source.get('data_gap') and source.get('direction_status')=='tracked' and source.get('source_activity_probability',0)>=.5:
                        self.last_measurement[key]=sample
                    last=self.last_measurement.get(key)
                    age=None if last is None else (sample-last)/FS
                    source['direction_measurement_age_s']=age
                    source['credible_direction']=bool(not source.get('data_gap') and age is not None and age<=.2 and
                        (source.get('direction_status')=='tracked' or (source.get('active') and source.get('smoothed_activity_probability',0)>=.5)))
                self.samples.append(sample);self.frames.append(row)
            if self.samples:
                cutoff=self.samples[-1]-self.limit
                while self.head<len(self.samples) and self.frames[self.head]['end']<cutoff:self.head+=1
                if self.head>1024:
                    del self.samples[:self.head];del self.frames[:self.head];self.head=0
                self.last_measurement={k:v for k,v in self.last_measurement.items() if v>=cutoff}

    def at(self,sample):
        with self.lock:
            i=bisect_right(self.samples,sample,lo=self.head)-1
            if i<self.head or self.frames[i]['end']<=sample:return []
            return [dict(row) for row in self.frames[i]['sources']]

    def associate(self,sample,directions,max_degrees=30):
        """One-to-one component/track association, never borrowing a future frame."""
        result=[None]*len(directions)
        if len(directions)==2 and distance(directions[0][0],directions[1][0])<30:return result
        candidates=[row for row in self.at(sample) if row.get('credible_direction')
            and row['direction_measurement_age_s']+(sample-row['sample'])/FS<=.2]
        # Exhaustive assignment is tiny (two sources), with unmatched permitted.
        choices=[None]+list(range(len(candidates)));best=(-1,float('-inf'));chosen=None;alternatives=[]
        for slots in itertools.product(choices,repeat=len(directions)):
            used=[s for s in slots if s is not None]
            if len(set(used))!=len(used):continue
            error=0;valid=True
            for k,s in enumerate(slots):
                if s is None:continue
                angle,score=directions[k];d=distance(angle,candidates[s]['direction_deg'])
                if score<.3 or d>max_degrees:valid=False;break
                error+=d
            rank=(len(used),-error)
            if valid:alternatives.append((rank,slots))
            if valid and rank>best:best=rank;chosen=slots
        if chosen:
            plausible=[slots for rank,slots in alternatives if rank[0]==best[0] and best[1]-rank[1]<=5]
            for k,s in enumerate(chosen):
                if s is not None and all(slots[k]==s for slots in plausible):
                    result[k]=dict(candidates[s],association_error_deg=distance(directions[k][0],candidates[s]['direction_deg']))
        return result

    def priors(self,begin,end,directions,tail_seconds=4,min_coverage=.6,max_spread_deg=8,allow_partial=False):
        """Recent capture-time SRP directions eligible to constrain a filter."""
        begin=max(begin,end-round(tail_seconds*FS));samples=list(range(begin,end,FS//10))
        values=[[],[]];ids=[set(),set()]
        for sample in samples:
            for k,row in enumerate(self.associate(sample,directions)):
                if row is not None:values[k].append(row['direction_deg']);ids[k].add(row['native_source_id'])
        rows=[];angles=[];reason=None
        latest=self.associate(end-1,directions)
        for k,observed in enumerate(values):
            coverage=len(observed)/max(len(samples),1)
            center=None;spread=None
            if observed:
                anchor=directions[k][0];delta=(np.array(observed)-anchor+180)%360-180
                center=float((anchor+np.median(delta))%360)
                spread=float(np.quantile(abs((np.array(observed)-center+180)%360-180),.9))
            why=None
            if latest[k] is None:why='no_current_srp_evidence_for_learning_window'
            elif coverage<min_coverage:why='insufficient_srp_coverage'
            elif len(ids[k])!=1:why='srp_identity_changed'
            elif spread>max_spread_deg:why='srp_direction_moving_or_unstable'
            reason=reason or why
            rows.append(dict(component=k+1,coverage=coverage,direction_deg=center,spread_p90_deg=spread,native_source_ids=sorted(ids[k]),eligible=why is None,reason=why))
            angles.append(center if why is None else None)
        eligible=any(row['eligible'] for row in rows) if allow_partial else reason is None
        report=dict(window_start_sample=begin,window_end_sample=end,sources=rows,
            eligible=eligible,all_directions_eligible=reason is None,reason='partial_srp_evidence' if eligible and reason is not None else reason)
        return (angles if eligible else None),report


def gcc_diagnostic(samples,start_sample,sources=(),interpolation=8):
    """Positive lag means the first named microphone receives the sound later."""
    x=np.asarray(samples,dtype=float)
    if x.shape!=(4096,4) or not np.isfinite(x).all():raise ValueError('GCC diagnostic requires 4096 finite four-channel samples')
    nfft=8192;freq=np.fft.rfftfreq(nfft,1/FS);band=(freq>=150)&(freq<=4000)
    X=np.fft.rfft((x-x.mean(axis=0))*np.hanning(len(x))[:,None],n=nfft,axis=0)
    rows=[]
    for a in range(4):
        for b in range(a):
            spacing=float(np.linalg.norm(POSITIONS[a]-POSITIONS[b]));maximum=spacing/343*FS
            cross=X[:,a]*X[:,b].conj();power=float(np.sum(abs(cross[band])))
            phat=np.zeros_like(cross);phat[band]=cross[band]/np.maximum(abs(cross[band]),1e-20)
            corr=np.fft.irfft(phat,n=nfft*interpolation)*interpolation
            lags=np.arange(-int(np.floor(maximum*interpolation)),int(np.floor(maximum*interpolation))+1)
            response=corr[lags%(nfft*interpolation)];peaks=[]
            if power>1e-10:
                local=np.where((response>=np.r_[-np.inf,response[:-1]])&(response>=np.r_[response[1:],-np.inf])&(response>0))[0]
                for j in sorted(local,key=lambda j:response[j],reverse=True):
                    delay=float(lags[j]/interpolation)
                    if any(abs(delay-p['tdoa_samples'])<1 for p in peaks):continue
                    peaks.append(dict(tdoa_samples=delay,tdoa_us=delay/FS*1e6,correlation=float(response[j])))
                    if len(peaks)==3:break
            expected=[]
            for source in sources:
                if not source.get('credible_direction',source.get('direction_status')=='tracked') or source.get('data_gap'):continue
                angle=source['direction_deg'];u=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
                delay=float(-(POSITIONS[a]-POSITIONS[b])@u/343*FS)
                expected.append(dict(native_source_id=source.get('native_source_id'),direction_deg=angle,
                    direction_status=source.get('direction_status'),
                    predicted_tdoa_samples=delay,predicted_tdoa_us=delay/FS*1e6,
                    gcc_response=float(np.interp(delay,lags/interpolation,response))))
            rows.append(dict(pair=[CHANNELS[a],CHANNELS[b]],channel_indices=[a,b],spacing_m=spacing,
                maximum_physical_delay_samples=maximum,measured_peak_tdoa_samples=peaks[0]['tdoa_samples'] if peaks else None,
                candidates=peaks,predictions_from_srp=expected,valid=bool(peaks)))
    return dict(event='gcc_phat_diagnostic',start_sample=int(start_sample),end_sample=int(start_sample+len(x)),
        sample_rate=FS,band_hz=[150,4000],interpolation=interpolation,
        lag_convention='arrival_time_first_microphone_minus_second',
        source_assignment='mixture_peaks_unassigned_srp_delays_are_predictions',pairs=rows)


class LocalizationEvidence:
    def __init__(self,folder,storage=None,history_seconds=120):
        self.folder=Path(folder)/'.localization';self.folder.mkdir(exist_ok=True)
        self.history=TrackHistory(history_seconds);self.last_logged=-FS
        config=dict(primary='odas_srp_phat_hsda',tracking='odas_kalman',channels=CHANNELS,
            positions_m=POSITIONS.tolist(),sample_rate=FS,history_seconds=history_seconds,
            srp_log_interval_seconds=.2,gcc_log_interval_seconds=1,gcc_window_samples=4096,
            gcc_lag_convention='arrival_time_first_microphone_minus_second',association_max_degrees=30,
            association_ambiguity_margin_degrees=5,
            max_prediction_age_seconds=.2,
            gcc_peaks_are_unassigned_mixture_candidates=True)
        (self.folder/'config.json').write_text(json.dumps(config,indent=2))
        self.metadata_paths=[self.folder/'config.json']
        if storage:
            self.srp_log=storage.log(self.folder/'srp_tracks.jsonl',Path(folder))
            self.gcc_log=storage.log(self.folder/'gcc_phat.jsonl',Path(folder))
        else:
            from storage_manager import RotatingLog
            self.srp_log=RotatingLog(self.folder/'srp_tracks.jsonl',8*1024*1024,3)
            self.gcc_log=RotatingLog(self.folder/'gcc_phat.jsonl',8*1024*1024,3)

    def add(self,outputs):
        self.history.add(outputs)
        for sample in sorted({m['sample'] for _,_,m in outputs}):
            if sample-self.last_logged<FS*.2:continue
            sources=self.history.at(sample)
            self.srp_log.write(json.dumps(dict(event='srp_tracks',sample=sample,time_s=sample/FS,
                localization_method='odas_srp_phat_hsda',tracking_method='odas_kalman',
                sources=[dict(track_id=r['track_id'],native_source_id=r['native_source_id'],
                    direction_deg=r['direction_deg'],direction_status=r['direction_status'],
                    credible_direction=r['credible_direction'],direction_measurement_age_s=r['direction_measurement_age_s'],
                    source_activity_probability=r['source_activity_probability'],data_gap=r['data_gap']) for r in sources]))+'\n')
            self.last_logged=sample

    def gcc(self,samples,start_sample,gap=False):
        if gap:
            row=dict(event='gcc_phat_diagnostic',start_sample=int(start_sample),end_sample=int(start_sample+len(samples)),valid=False,reason='data_gap')
        else:row=gcc_diagnostic(samples,start_sample,self.history.at(start_sample+len(samples)-1))
        self.gcc_log.write(json.dumps(row,allow_nan=False)+'\n')

    def close(self):self.srp_log.close();self.gcc_log.close()
