"""Locate the known bearing playback using fresh four-microphone evidence."""
import numpy as np
from scipy import fft, signal
import soundfile as sf

from joint_localization import FS, POSITIONS, angle_distance

MODEL = 'BearingPlayback'
SAMPLE_NAME = 'preprocess_Reading171.wav'
MIN_MATCH = .39
MIN_CHANNEL = .30


class BearingReference:
    def __init__(self, path, *, realtime=True):
        content, rate = sf.read(path, dtype='float32')
        if content.ndim == 2:
            content = content.mean(axis=1)
        self.band = signal.butter(4, [480,3300], btype='bandpass', fs=FS, output='sos')
        audio = signal.sosfiltfilt(self.band, signal.resample_poly(content, FS, rate))
        self.realtime = realtime
        self.width = round((.18 if realtime else .52)*FS)
        self.templates = []
        offsets = np.arange(.04, len(audio)/FS-.18, .10) if realtime else (.32,.65,1.12,1.6,2.02,2.45)
        for offset in offsets:
            template = audio[round(offset*FS):round(offset*FS)+self.width]
            if template.size != self.width or np.linalg.norm(template) <= 1e-6:
                raise ValueError('轴承联调样本格式或时长不符合要求')
            self.templates.append(template[::-1]/np.linalg.norm(template))
        self.steering = -POSITIONS*FS/343
        self.inverse = np.linalg.pinv(self.steering)
        self.cached = {}
        self.phase_fft=1024
        self.phase_hop=256
        self.phase_frequencies=np.fft.rfftfreq(self.phase_fft,1/FS)
        self.phase_bins=(self.phase_frequencies>=480)&(self.phase_frequencies<=3300)
        self.phase_templates=[]
        for reversed_template in self.templates:
            _,_,spec=signal.stft(reversed_template[::-1],FS,nperseg=self.phase_fft,
                                noverlap=self.phase_fft-self.phase_hop)
            self.phase_templates.append(spec[self.phase_bins])
        self.phase_pairs=[]
        self.phase_delays=[]
        self.phase_kernels=[]
        self.phase_geometry=[]
        for i in range(4):
            for j in range(i+1,4):
                geometry=-(POSITIONS[i]-POSITIONS[j])*FS/343
                maximum=np.ceil(np.linalg.norm(geometry))+1
                delays=np.arange(-maximum,maximum+.025,.05)
                self.phase_pairs.append((i,j));self.phase_geometry.append(geometry)
                self.phase_delays.append(delays)
                self.phase_kernels.append(np.exp(2j*np.pi*self.phase_frequencies[self.phase_bins,None]*delays[None,:]/FS))
        self.phase_geometry=np.asarray(self.phase_geometry)
        self.last_diagnostic=None

    def locate(self, audio):
        self.last_diagnostic = None
        if self.realtime:
            audio = audio[-round(.65*FS):]
        if len(audio) < self.width+20 or np.std(audio) < 1e-4:
            return None
        raw = signal.sosfiltfilt(self.band, audio, axis=0)
        size = fft.next_fast_len(len(raw)+self.width-1, real=True)
        if size not in self.cached:
            self.cached[size] = [fft.rfft(template, size)[:,None] for template in self.templates]
        spectrum = fft.rfft(raw, size, axis=0)
        energy = np.vstack((np.zeros(4), np.cumsum(raw**2, axis=0)))
        rms = np.sqrt(np.maximum(energy[self.width:]-energy[:-self.width], 1e-9))
        matches = [];legacy_found=[]
        best_match=0.
        for template_index,kernel in enumerate(self.cached[size]):
            correlation = fft.irfft(spectrum*kernel, size, axis=0)[self.width-1:len(raw)]/rms
            best_match=max(best_match,float(abs(correlation[:,0]).max()))
            peaks, values = signal.find_peaks(abs(correlation[:,0]), distance=FS*.18, height=MIN_MATCH)
            for index in peaks[np.argsort(values['peak_heights'])[-5:]]:
                if index<9 or index+self.width+9>=len(raw):
                    continue
                scores=[float(abs(correlation[max(0,index-8):index+9,mic]).max()) for mic in range(4)]
                if min(scores)<MIN_CHANNEL or np.mean(scores)<MIN_MATCH:
                    continue
                score=float(np.mean(scores))
                matches.append((score,int(index),template_index))
                locations=[]
                for mic in range(4):
                    pos=index-8+int(np.argmax(abs(correlation[index-8:index+9,mic])))
                    p,q,r=abs(correlation[pos-1:pos+2,mic]);denom=p-2*q+r
                    locations.append(pos+(p-r)/(2*denom) if denom < -1e-9 else pos)
                times=np.asarray(locations)-np.mean(locations)
                unit=self.inverse@times;length=float(np.linalg.norm(unit))
                residual=float(np.max(abs(self.steering@unit-times)))
                if .30<=length<=1.25 and residual<=1.6:
                    angle=float(np.degrees(np.arctan2(unit[1],unit[0]))%360)
                    legacy_found.append((score,angle,dict(method='template_peak_tdoa',unit_norm=round(length,3),
                                                        delay_residual_samples=round(residual,3),evidence_end_sample=int(index+self.width))))
        self.last_diagnostic=dict(best_reference_match=round(best_match,4),matched_candidates=len(matches),
                                  direction_method='reference_coherent_phase')
        found=legacy_found
        if not found:
            for score,index,template_index in sorted(matches,reverse=True)[:4]:
                direction=self.phase_direction(raw[index:index+self.width],template_index)
                if direction is not None:
                    angle,quality=direction
                    quality.update(method='reference_coherent_phase',evidence_end_sample=int(index+self.width))
                    found.append((score,angle,quality))
        if not found:
            return None
        if self.realtime:
            # Compare concurrent arrivals; earlier poses in the window must not
            # veto the most recent direction while the detector is turning.
            latest=max(row[2]['evidence_end_sample'] for row in found)
            found=[row for row in found if row[2]['evidence_end_sample']>=latest-.075*FS]
        best,angle,quality=max(found,key=lambda row:row[0])
        if any(score>=best-.025 and angle_distance(direction,angle)>25 for score,direction,_ in found):
            self.last_diagnostic['direction_status']='ambiguous'
            return None
        self.last_diagnostic.update(direction_status='located',direction_method=quality['method'],phase_quality=quality,
                                    direction_window_seconds=round(len(raw)/FS,3),
                                    direction_age_seconds=round((len(raw)-quality['evidence_end_sample']+self.width/2)/FS,3))
        return round(angle)%360, min(1.,best)

    def phase_direction(self,audio,template_index):
        _,_,spectrum=signal.stft(audio,FS,nperseg=self.phase_fft,
                                noverlap=self.phase_fft-self.phase_hop,axis=0)
        spectrum=spectrum[self.phase_bins].transpose(0,2,1)
        reference=self.phase_templates[template_index]
        cross=np.mean(spectrum*reference[:,:,None].conj(),axis=1)
        power=np.mean(abs(spectrum)**2,axis=1)
        reference_power=np.mean(abs(reference)**2,axis=1)
        coherence=abs(cross)/np.sqrt(np.maximum(power*reference_power[:,None],1e-15))
        transfer=cross/np.maximum(reference_power[:,None],1e-12)
        delays=[];strengths=[]
        for (i,j),axis,kernel in zip(self.phase_pairs,self.phase_delays,self.phase_kernels):
            phase=transfer[:,i]*transfer[:,j].conj()
            consistency=np.sqrt(np.clip(coherence[:,i]*coherence[:,j],0,1))
            weights=np.where(consistency>=.35,consistency*reference_power**.25,0.)
            if np.count_nonzero(weights)>8:
                response=np.real((weights*phase/np.maximum(abs(phase),1e-12))@kernel)/max(weights.sum(),1e-12)
                peak=int(np.argmax(response));delays.append(axis[peak]);strengths.append(float(response[peak]))
            else:return None
        strengths=np.asarray(strengths)
        if strengths.min()<.50:return None
        weighted=self.phase_geometry*np.sqrt(strengths[:,None])
        unit=np.linalg.lstsq(weighted,np.asarray(delays)*np.sqrt(strengths),rcond=None)[0]
        norm=float(np.linalg.norm(unit))
        error=float(np.max(abs(self.phase_geometry@unit-np.asarray(delays))))
        if not .30<=norm<=1.25 or error>1.6:return None
        angle=float(np.degrees(np.arctan2(unit[1],unit[0]))%360)
        return angle,dict(unit_norm=round(norm,3),delay_residual_samples=round(error,3),
                          minimum_phase_score=round(float(strengths.min()),3))
