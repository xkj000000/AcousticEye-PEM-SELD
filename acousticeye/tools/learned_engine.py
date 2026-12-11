"""Bounded buffered ILRMA worker; the acquisition thread never runs a fit."""
from dataclasses import dataclass,asdict
import json
from pathlib import Path
import queue
import threading
import time
import numpy as np
from learned_music_separation import LearnedConfig,separate,apply_filters,FS
from spatial_postfilter import SpatialGateConfig

HOP=256
_pool_lock=threading.Lock()
_pool_controller=None


@dataclass
class StreamConfig:
    learn_start_seconds: float=6
    window_seconds: float=12
    update_seconds: float=6
    initial_iterations: int=50
    update_iterations: int=5
    bases: int=8
    fft_size: int=2048
    max_buffer_seconds: float=60
    activity_floor_dbfs: float=-60
    activity_release_seconds: float=.2
    use_odas_localization: bool=True
    gcc_diagnostics_enabled: bool=True
    srp_guidance_enabled: bool=False
    srp_guidance_mode: str='minimum_change'
    guidance_max_change_power_ratio: float=.3
    guidance_tail_seconds: float=4
    guidance_min_coverage: float=.6
    guidance_max_spread_deg: float=8
    dereverb_enabled: bool=False
    wpe_taps: int=10
    wpe_delay: int=3
    wpe_initial_iterations: int=3
    wpe_update_iterations: int=1
    direction_gate_enabled: bool=False
    direction_gate_dominance_db: float=SpatialGateConfig.dominance_db
    direction_gate_minimum_gain: float=.25

    def __post_init__(self):
        if type(self.use_odas_localization) is not bool:raise ValueError('use_odas_localization must be boolean')
        if type(self.gcc_diagnostics_enabled) is not bool:raise ValueError('gcc_diagnostics_enabled must be boolean')
        if type(self.srp_guidance_enabled) is not bool:raise ValueError('srp_guidance_enabled must be boolean')
        if self.srp_guidance_mode not in ('minimum_change','frequency_alignment'):raise ValueError('Unknown SRP guidance mode')
        if self.srp_guidance_enabled and not self.use_odas_localization:raise ValueError('SRP guidance requires ODAS localization')
        from srp_guided_filter import GuidanceConfig
        GuidanceConfig(max_change_power_ratio=self.guidance_max_change_power_ratio)
        if not 1<=self.guidance_tail_seconds<=8 or not .5<=self.guidance_min_coverage<=1 or not 1<=self.guidance_max_spread_deg<=15:
            raise ValueError('Invalid SRP guidance evidence thresholds')
        if type(self.direction_gate_enabled) is not bool:raise ValueError('direction_gate_enabled must be boolean')
        self.spatial_gate_config()
        if type(self.dereverb_enabled) is not bool:raise ValueError('dereverb_enabled must be boolean')
        from wpe_backend import WpeConfig
        for iterations in (self.wpe_initial_iterations,self.wpe_update_iterations):
            WpeConfig(self.wpe_taps,self.wpe_delay,iterations)
        if not 0<=self.learn_start_seconds<=30 or not 1<=self.window_seconds<=20:
            raise ValueError('Invalid learning context')
        if not .5<=self.update_seconds<=self.window_seconds or not 30<=self.max_buffer_seconds<=180:
            raise ValueError('Invalid update or buffer duration')
        for value in (self.learn_start_seconds,self.window_seconds,self.update_seconds):
            if abs(value*FS/HOP-round(value*FS/HOP))>1e-6:raise ValueError('Durations must align to device hops')
        if not -100<=self.activity_floor_dbfs<=-10 or not 0<=self.activity_release_seconds<=5:
            raise ValueError('Invalid activity parameters')
        for iterations in (self.initial_iterations,self.update_iterations):
            LearnedConfig(self.fft_size,self.fft_size//4,self.bases,iterations)

    def spatial_gate_config(self):
        gate = SpatialGateConfig(self.direction_gate_dominance_db, self.direction_gate_minimum_gain)
        return gate if self.direction_gate_enabled else None


def estimate_directions(filters,fft_size):
    """Six-pair PHAT scan of learned spatial transfer vectors; estimates only."""
    positions=np.array([[.025,0],[-.025,0],[0,.025],[0,-.025]])
    f=np.fft.rfftfreq(fft_size,1/FS);band=(f>=400)&(f<=3500)
    mixing=np.linalg.pinv(filters[band],rcond=1e-5)
    angles=np.arange(360);u=np.array([np.cos(np.deg2rad(angles)),np.sin(np.deg2rad(angles))])
    scores=np.zeros((360,2));pairs=0
    for a in range(4):
        for b in range(a):
            phase=mixing[:,a,:]*mixing[:,b,:].conj();phase/=np.maximum(abs(phase),1e-12)
            delay=(positions[a]-positions[b])@u/343
            dictionary=np.exp(2j*np.pi*f[band,None]*delay[None,:])
            scores+=(dictionary.conj().T@phase).real/np.sum(band);pairs+=1
    scores/=pairs
    return [(float(np.argmax(scores[:,k])),float(scores[:,k].max())) for k in range(2)]


class LearnedEngine:
    owns_timestamps=True
    localization_method='odas_srp_phat_hsda_component_association'
    def __init__(self,folder,max_sources=2,start_index=0,offline=False,config=None,storage=None,models_only=False):
        if max_sources!=2:raise ValueError('Buffered ILRMA currently requires --max-sources 2')
        self.config=config or StreamConfig();self.profile=asdict(self.config)
        self.models_only=models_only;self.live_model=None
        self.folder=Path(folder).resolve()/'.learned';self.folder.mkdir(parents=True,exist_ok=True)
        (self.folder/'config.json').write_text(json.dumps(self.profile,indent=2))
        self.metadata_paths=[self.folder/name for name in ('config.json','runtime.json','updates.jsonl','filters_initial.npz','filters_latest.npz','filters_latest.npz.tmp')]
        if self.config.dereverb_enabled:
            self.metadata_paths.extend(self.folder/name for name in ('wpe_initial.npz','wpe_latest.npz','wpe_latest.npz.tmp'))
        if self.config.srp_guidance_enabled:
            self.metadata_paths.extend(self.folder/name for name in ('filters_unguided_latest.npz','filters_unguided_latest.npz.tmp'))
        self.start_index=start_index;self.offline=offline;self.audio_fft=self.config.fft_size
        self.audio_latency_samples=0;self.spatial=None;self.tracks={}
        self.display_outputs=[];self.display_revision=0;self.display_sample=start_index
        self.input=queue.Queue(round(self.config.max_buffer_seconds*FS/HOP));self.output=queue.Queue(4)
        self.stop=threading.Event();self.done=threading.Event();self.error=None;self.finished=False;self.closed=False
        self.received=start_index;self.emitted=start_index;self.pending=None;self.gaps=[]
        self.phase='collecting';self.iteration=0;self.updates=0;self.max_queue=0;self.states={}
        if storage:
            self.metadata_paths.remove(self.folder/'updates.jsonl')
            self.log=storage.log(self.folder/'updates.jsonl',Path(folder))
        else:self.log=(self.folder/'updates.jsonl').open('w',encoding='utf-8',buffering=1)
        self.locator=None;self.located={};self.evidence=None;self.model_directions=[(0.,0.),(0.,0.)]
        if self.config.use_odas_localization:
            from odas_engine import OdasEngine
            try:self.locator=OdasEngine(folder,2,start_index,offline=offline,used_for_localization=True)
            except BaseException:self.log.close();raise
            self.metadata_paths.extend([Path(folder).resolve()/'.odas'/n for n in ('config.cfg','profile.json','engine.log','runtime.json')])
            from localization_evidence import LocalizationEvidence
            try:self.evidence=LocalizationEvidence(folder,storage,max(120,self.config.max_buffer_seconds+30))
            except BaseException:self.locator.close();self.log.close();raise
            self.metadata_paths.extend(self.evidence.metadata_paths)
        else:self.localization_method='learned_rtf_six_pair_phat'
        self.thread=threading.Thread(target=self._worker,name='ilrma-fit-and-output',daemon=True);self.thread.start()

    def _event(self,kind,**data):self.log.write(json.dumps(dict(event=kind,**data),allow_nan=False)+'\n')
    def _progress(self,i,total):
        self.iteration=i
        if self.stop.is_set():raise RuntimeError('ILRMA worker cancelled')

    def _wpe_progress(self):
        if self.stop.is_set():raise RuntimeError('WPE worker cancelled')

    def _post(self,start,raw,audio,model):
        while not self.stop.is_set():
            try:self.output.put((start,raw,audio,model),timeout=.1);return
            except queue.Full:continue

    def _worker(self):
        try:
            from threadpoolctl import threadpool_limits
            # BLAS limits are process-wide. Keep one controller for all session
            # workers so a retiring worker cannot restore 24 threads underneath
            # a new session's fit.
            global _pool_controller
            with _pool_lock:
                if _pool_controller is None:_pool_controller=threadpool_limits(limits=1)
            self._run()
        except BaseException as error:
            if not self.stop.is_set():self.error=type(error).__name__+': '+str(error);self.phase='failed'
        finally:self.done.set()

    def _run(self):
        window=round(self.config.window_seconds*FS);step=round(self.config.update_seconds*FS)
        first=round(self.config.learn_start_seconds*FS)+window
        history=np.empty((0,4));history_start=self.start_index;end=self.start_index
        next_end=end+first;emitted=end;previous=None;filters=None;model=None;held=None;eof=False
        overlap=self.config.fft_size;parts=[];size=0;wpe_filter=None;next_gcc=self.start_index+4096
        if self.config.dereverb_enabled:
            from wpe_backend import fit as fit_wpe,apply as apply_wpe,WpeConfig
            # Hold enough uncommitted output for prediction history and the two
            # STFT operations; raw data is retained beyond the training window.
            overlap=max(overlap,(self.config.wpe_delay+self.config.wpe_taps+2)*(self.config.fft_size//4))
            overlap=((overlap+HOP-1)//HOP)*HOP
        while not self.stop.is_set():
            while end+size<next_end and not eof and not self.stop.is_set():
                try:item=self.input.get(timeout=.2)
                except queue.Empty:continue
                if item is None:eof=True;break
                index,samples=item
                if index!=end+size:raise ValueError('Non-contiguous ILRMA input')
                parts.append(samples);size+=len(samples)
            if self.stop.is_set():return
            if not size and eof:break
            if parts:
                fresh=np.concatenate(parts);history=np.concatenate((history,fresh));end+=size;parts=[];size=0
            if filters is None and eof and end-self.start_index<first:
                self.phase='insufficient_data'
                self._event('no_model',required_seconds=first/FS,captured_seconds=(end-self.start_index)/FS)
                print('[ILRMA] 本场不足%.1f秒，未生成可信分离结果；原始缓存仍保存。'%(first/FS),flush=True)
                return
            if len(history)<self.config.fft_size:
                if eof:raise ValueError('录音不足一个分析窗；原始数据仍会保存')
                continue
            learn_begin=max(history_start,end-window)
            training=history[learn_begin-history_start:]
            # Gaps are marked on output; never learn propagation from inserted zeros.
            clean=not any(a<end and b>learn_begin for a,b in self.gaps)
            if not clean and filters is None and not self.models_only:raise ValueError('初始学习区间有缺帧，不能建立可信分离模型；请检查原始录音')
            if not clean:self._event('update_skipped',sample=end,reason='data_gap_in_learning_window')
            if clean:
                candidate_wpe=wpe_filter
                wpe_metrics=None;fit_training=training
                if self.config.dereverb_enabled:
                    self.phase='dereverberating'
                    wpe_cfg=WpeConfig(self.config.wpe_taps,self.config.wpe_delay,
                        self.config.wpe_initial_iterations if wpe_filter is None else self.config.wpe_update_iterations)
                    fit_training,candidate_wpe,wpe_metrics=fit_wpe(training,self.config.fft_size,
                        self.config.fft_size//4,wpe_cfg,previous=wpe_filter,progress=self._wpe_progress)
                self.phase='learning' if previous is None else 'updating'
                cfg=LearnedConfig(self.config.fft_size,self.config.fft_size//4,self.config.bases,
                    self.config.initial_iterations if previous is None else self.config.update_iterations)
                try:
                    _,metrics,new_filters,new_state=separate(fit_training,cfg,self._progress,previous=previous,return_state=True)
                    if np.any(new_filters):
                        # Direction identity comes from the unguided demixer;
                        # constrained filters must not create their own evidence.
                        angles=estimate_directions(new_filters,self.config.fft_size)
                        guidance=dict(applied=False,reason='disabled')
                        if self.config.srp_guidance_enabled:
                            from srp_guided_filter import constrain,align_frequencies,GuidanceConfig
                            unguided_tmp=self.folder/'filters_unguided_latest.npz.tmp'
                            with unguided_tmp.open('wb') as handle:np.savez_compressed(handle,filters=new_filters)
                            unguided_tmp.replace(self.folder/'filters_unguided_latest.npz')
                            priors,prior_audit=self.evidence.history.priors(learn_begin,end,angles,
                                self.config.guidance_tail_seconds,self.config.guidance_min_coverage,self.config.guidance_max_spread_deg,
                                allow_partial=self.config.srp_guidance_mode=='minimum_change')
                            if priors is not None:
                                try:
                                    if self.config.srp_guidance_mode=='frequency_alignment':
                                        new_filters,guidance=align_frequencies(training,fit_training,new_filters,priors,self.config.fft_size,self.config.fft_size//4)
                                    else:
                                        new_filters,guidance=constrain(training,fit_training,new_filters,priors,
                                            self.config.fft_size,self.config.fft_size//4,
                                            GuidanceConfig(max_change_power_ratio=self.config.guidance_max_change_power_ratio))
                                except (ValueError,np.linalg.LinAlgError,RuntimeError) as error:
                                    guidance=dict(applied=False,reason='guidance_failed',error=str(error))
                            else:guidance=dict(applied=False,reason=prior_audit['reason'])
                            guidance['srp_evidence']=prior_audit
                        filters,previous=new_filters,new_state;wpe_filter=candidate_wpe
                        self.updates+=1
                        model=dict(generation=self.updates,window_start=learn_begin,window_end=end,
                            directions=angles,fit_seconds=metrics['processing_seconds'],warm_started=metrics.get('warm_started',False),
                            dereverberation=wpe_metrics,direction_guidance=guidance)
                        temporary=self.folder/'filters_latest.npz.tmp'
                        with temporary.open('wb') as handle:np.savez_compressed(handle,filters=filters)
                        temporary.replace(self.folder/'filters_latest.npz')
                        if self.updates==1:
                            with (self.folder/'filters_initial.npz').open('wb') as handle:np.savez_compressed(handle,filters=filters)
                        if wpe_filter is not None:
                            temporary=self.folder/'wpe_latest.npz.tmp'
                            with temporary.open('wb') as handle:np.savez_compressed(handle,coefficients=wpe_filter)
                            temporary.replace(self.folder/'wpe_latest.npz')
                            if self.updates==1:
                                with (self.folder/'wpe_initial.npz').open('wb') as handle:np.savez_compressed(handle,coefficients=wpe_filter)
                        self._event('model',**model,loss=metrics.get('loss_final'))
                        self.live_model=(model,filters,wpe_filter)
                except ValueError as error:
                    if filters is None and not self.models_only:raise
                    self._event('update_rejected',sample=end,reason=str(error))
            if self.models_only:
                retain=max(self.start_index,end-window)
                history=history[retain-history_start:].copy();history_start=retain
                next_end=end+step;self.phase='monitoring'
                if eof:break
                continue
            if filters is None:
                # Real digital silence has no directions or manufactured audio.
                filters=np.zeros((self.config.fft_size//2+1,2,4),complex)
                model=dict(generation=0,window_start=learn_begin,window_end=end,directions=[(0.,0.),(0.,0.)],fit_seconds=0,warm_started=False)
            self.phase='separating'
            processed=history
            if wpe_filter is not None:
                processed=apply_wpe(history,wpe_filter,self.config.fft_size,self.config.fft_size//4,
                    WpeConfig(self.config.wpe_taps,self.config.wpe_delay,1))
            gate = self.config.spatial_gate_config()
            cfg = LearnedConfig(self.config.fft_size, self.config.fft_size//4, self.config.bases, 1,
                                direction_gate=gate)
            audio=apply_filters(processed, filters, cfg)
            begin=emitted-history_start;stop=end-history_start if eof else max(begin,end-history_start-overlap)
            block=audio[begin:stop].copy()
            if self.evidence is not None and self.config.gcc_diagnostics_enabled:
                while next_gcc<=end:
                    gcc_start=next_gcc-4096
                    if gcc_start>=history_start:
                        gap=any(a<next_gcc and b>gcc_start for a,b in self.gaps)
                        self.evidence.gcc(history[gcc_start-history_start:next_gcc-history_start],gcc_start,gap)
                    next_gcc+=FS
            if held is not None and len(block):
                count=min(len(held),len(block));blend=np.linspace(0,1,count)[:,None]
                block[:count]=held[:count]*(1-blend)+block[:count]*blend
            if len(block):self._post(emitted,history[begin:stop].copy(),block,model)
            emitted=history_start+stop;held=audio[stop:].copy()
            retain=max(self.start_index,end-window-(overlap if self.config.dereverb_enabled else 0))
            history=history[retain-history_start:].copy();history_start=retain
            next_end=end+step;self.phase='monitoring'
            if eof:break
        if held is not None and len(held) and emitted<end:
            # EOF can arrive immediately after a complete update boundary.
            raw=history[emitted-history_start:]
            self._post(emitted,raw,held,model)
        self.phase='complete'

    def _check(self):
        if self.error:raise RuntimeError('ILRMA后台失败: '+self.error)

    def process(self,samples,index,detect=True):
        self._check()
        if self.finished:raise RuntimeError('ILRMA input already finished')
        if index!=self.received:raise ValueError('ILRMA input clock mismatch')
        if not detect:self.gaps.append((index,index+len(samples)))
        if self.locator is not None:
            self._locate(self.locator.process(samples,index,detect))
        try:self.input.put((index,np.asarray(samples,dtype=np.float32).copy()),block=self.offline,timeout=120 if self.offline else None)
        except queue.Full:raise RuntimeError('ILRMA积压达到缓冲上限；已停止，避免静默丢音') from None
        self.received+=len(samples);self.max_queue=max(self.max_queue,self.input.qsize())
        return [] if self.models_only else self._drain()

    def _locate(self,outputs):
        now=time.monotonic()
        if self.evidence is not None:self.evidence.add(outputs)
        for key,audio,info in outputs:
            self.located[key]=dict(angle=info['direction_deg'],active=info['active'],updated=now,
                sample=info['sample'],end_sample=info['sample']+len(audio),native_source_id=info['native_source_id'])
        self.located={key:value for key,value in self.located.items() if now-value['updated']<=.75}

    def live_source(self,source_id):
        if source_id not in (1,2):return None
        if abs((self.model_directions[0][0]-self.model_directions[1][0]+180)%360-180)<30:return None
        angle,score=self.model_directions[source_id-1]
        if score<.3:return None
        candidates=[v for v in list(self.located.values()) if v['active'] and time.monotonic()-v['updated']<=.75
            and self.received-v['end_sample']<=FS*.75]
        if not candidates:return None
        association=self.evidence.history.associate(max(v['sample'] for v in candidates),self.model_directions)[source_id-1]
        if association is None:return None
        current=self.located.get(association['track_id'])
        return dict(current) if current is not None and current in candidates else None

    def _drain(self,limit=20):
        self._check();outputs=[];frames=0
        while frames<limit:
            if self.pending is None:
                try:self.pending=[*self.output.get_nowait(),0]
                except queue.Empty:break
            start,raw,audio,model,offset=self.pending
            self.model_directions=model['directions']
            count=min(HOP,len(audio)-offset);index=start+offset
            x=raw[offset:offset+count];y=audio[offset:offset+count]
            gap=any(a<index+count and b>index for a,b in self.gaps)
            associated=self.evidence.history.associate(index,model['directions']) if self.evidence is not None else [None,None]
            latest=[]
            for k in range(2):
                level=20*np.log10(max(float(np.std(y[:,k])),1e-8));evidence=bool(level>=self.config.activity_floor_dbfs and not gap)
                state=self.states.setdefault(k,dict(active=False,off=0))
                if evidence:state.update(active=True,off=0)
                else:
                    state['off']+=count
                    if state['off']>=FS*self.config.activity_release_seconds:state['active']=False
                angle,score=model['directions'][k];key=k+1
                info=dict(sample=index,time_s=index/FS,direction_deg=angle,direction_status='learned_interval_estimate',direction_age_s=None,
                    direction_valid=bool(score>=.3 and model['generation']>0 and
                        abs((model['directions'][0][0]-model['directions'][1][0]+180)%360-180)>=30),spatial_score=score,
                    input_dbfs=float(20*np.log10(max(float(np.std(x)),1e-8))),output_dbfs=float(level),
                    active=bool(state['active'] and not gap),sound_evidence=evidence,
                    localization_method=self.localization_method,enhancement_method=('nara_wpe_ssspy_ilrma_buffered' if self.config.dereverb_enabled else 'ssspy_ilrma_buffered'),enhancement_version=2 if self.config.dereverb_enabled else 1,
                    dereverberation_enabled=bool(self.config.dereverb_enabled and model['generation']),
                    activity_method='separated_audio_level',separation_ready=bool(model['generation']),
                    model_generation=model['generation'],model_window_start_sample=model['window_start'],model_window_end_sample=model['window_end'],
                    algorithmic_latency_samples=max(0,model['window_end']-index-count),stft_window_samples=self.config.fft_size,
                    processing_backlog_samples=max(0,self.received-index-count),
                    data_gap=gap,transient_candidate=False)
                info.update(learned_direction_deg=angle,learned_spatial_score=score)
                if self.config.direction_gate_enabled:
                    info['enhancement_method'] += '+spatial_gate'
                guidance=model.get('direction_guidance',{});guided=guidance.get('applied',False)
                component_reason=guidance.get('reason')
                if guidance.get('sources'):
                    guided=guided and guidance['sources'][k]['applied_frequencies']>0
                    component_reason=guidance['sources'][k].get('reason',component_reason)
                info.update(direction_guidance_applied=guided,direction_guidance_reason=component_reason)
                if guided:
                    info['enhancement_method']+='+'+model['direction_guidance']['method']
                    info['enhancement_version']=3
                native=associated[k]
                if native is not None:
                    info.update(direction_deg=native['direction_deg'],direction_status=native['direction_status'],direction_valid=not gap,
                        direction_sample=native['sample'],direction_age_s=(index-native['sample'])/FS,
                        direction_measurement_age_s=native['direction_measurement_age_s']+(index-native['sample'])/FS,
                        direction_association_error_deg=native['association_error_deg'],
                        native_source_id=native['native_source_id'],native_track_id=native['track_id'],
                        spatial_score=native['spatial_score'],localization_method='odas_srp_phat_hsda',tracking_method='odas_kalman')
                elif self.evidence is not None:
                    info.update(direction_status='unconfirmed_interval_estimate',direction_valid=False,
                        direction_sample=None,localization_method='learned_rtf_six_pair_phat',
                        direction_unconfirmed_reason='no_matching_srp_track_at_capture_time')
                item=(key,y[:,k].copy(),info);outputs.append(item);latest.append(item)
            self.tracks={k+1:dict(hits=3,angle=model['directions'][k][0]) for k in range(2)}
            self.display_outputs=latest;self.display_sample=index;self.display_revision+=1
            self.emitted=index+count;self.pending[-1]+=count;frames+=1
            if self.pending[-1]==len(audio):self.pending=None
        return outputs

    def preroll_filter(self,*args):return None

    def finish(self,end):
        if self.finished:return []
        self.finished=True;outputs=[];deadline=time.monotonic()+180
        if self.locator is not None:self._locate(self.locator.finish(end))
        while True:
            self._check()
            try:self.input.put_nowait(None);break
            except queue.Full:
                outputs.extend(self._drain(300));time.sleep(.005)
                if time.monotonic()>deadline:raise TimeoutError('ILRMA收尾输入超时')
        while not (self.done.is_set() and self.output.empty() and self.pending is None):
            outputs.extend(self._drain(300))
            if time.monotonic()>deadline:raise TimeoutError('ILRMA收尾超时；原始缓存仍会保存')
            time.sleep(.002)
        self._check()
        if self.emitted!=end and self.phase!='insufficient_data':raise RuntimeError('ILRMA输出长度与采样时钟不一致')
        return outputs

    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set();self.thread.join(timeout=5)
        if self.locator is not None:self.locator.close()
        if self.evidence is not None:self.evidence.close()
        self.log.close()
        (self.folder/'runtime.json').write_text(json.dumps(dict(engine='buffered_wpe_ilrma' if self.config.dereverb_enabled else 'buffered_ilrma',received_samples=self.received-self.start_index,
            emitted_samples=self.emitted-self.start_index,model_updates=self.updates,max_input_queue_frames=self.max_queue,
            phase=self.phase,error=self.error,worker_alive=self.thread.is_alive()),indent=2))
