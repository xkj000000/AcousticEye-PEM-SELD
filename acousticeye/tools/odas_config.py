"""Configure the complete pinned ODAS engine for AcousticEye's real array."""
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
FS,HOP,FRAME=48000,512,1024
LATENCY=1024  # Verified end-to-end with a known synchronized PCM reference.


def load_profile():
    profile=json.loads((ROOT/'odas_config.json').read_text(encoding='utf-8'))
    if not -80<=profile['min_elevation_deg']<profile['max_elevation_deg']<=80:
        raise ValueError('ODAS elevation limits must satisfy -80 <= min < max <= 80')
    if not .01<=profile['activity_smoothing_seconds']<=2 or not 0<profile['activity_probability_threshold']<1:
        raise ValueError('Invalid ODAS activity smoothing or probability')
    if not -120<=profile['activity_floor_dbfs']<=0 or not 0<=profile['activity_release_seconds']<=5:
        raise ValueError('Invalid ODAS activity level or release')
    hit_probability = profile.setdefault('scan_min_hit_probability', 0.5)
    if type(hit_probability) not in (int, float) or not 0 < hit_probability < 1:
        raise ValueError('ODAS scan_min_hit_probability must be between 0 and 1')
    return profile


def replace_group(text,name,opening,replacement):
    match=re.search(r'\b'+re.escape(name)+r'\s*[:=]\s*'+re.escape(opening),text)
    if match is None:raise ValueError('Missing ODAS section '+name)
    begin=match.end()-1;closing={"{":"}","(":")"}[opening];depth=1;index=begin+1
    while depth:
        if text[index]==opening:depth+=1
        if text[index]==closing:depth-=1
        index+=1
    return text[:begin]+replacement+text[index:]


def interface(kind,**kwargs):
    fields=' '.join('%s = %s;'%(name,json.dumps(value)) for name,value in kwargs.items())
    return '{ type = "%s"; %s }'%(kind,fields)


def make_config(input_interface,track_interface,separated_interface,postfiltered_interface,
                potential_interface=None,separation='dgss',max_sources=2,*,scan_min_hit_probability=0.5):
    if separation not in ('dds','dgss'):raise ValueError('Unknown ODAS separation mode')
    if not 1<=max_sources<=4:raise ValueError('ODAS supports 1..4 tracks here')
    template=ROOT/'external/odas-upstream/config/odaslive/respeaker_usb_4_mic_array.cfg'
    text=template.read_text()
    text=re.sub(r'\bfS\s*=\s*16000;',f'fS = {FS};',text)
    text=re.sub(r'\bhopSize\s*=\s*128;',f'hopSize = {HOP};',text)
    text=re.sub(r'\bframeSize\s*=\s*256;',f'frameSize = {FRAME};',text)
    text=text.replace('mu = 16000;','mu = 48000;').replace('nChannels = 6;','nChannels = 4;')
    raw='{ fS = 48000; hopSize = 512; nBits = 16; nChannels = 4; interface: '+input_interface+'; }'
    text=replace_group(text,'raw','{',raw)
    text=replace_group(text,'map','(','(1, 2, 3, 4)')
    mics=[]
    for x,y in ((.025,0),(-.025,0),(0,.025),(0,-.025)):
        mics.append('{ mu = (%.4f, %.4f, 0.0); sigma2 = (0.,0.,0.,0.,0.,0.,0.,0.,0.); direction = (0.,0.,1.); angle = (80.,100.); }'%(x,y))
    text=replace_group(text,'mics','(','(\n'+',\n'.join(mics)+'\n)')
    # This four-microphone board is coplanar. A near-horizontal search avoids
    # spending both track slots on the same upper/lower mirror solution.
    profile=load_profile();low=profile['min_elevation_deg'];high=profile['max_elevation_deg']
    # With automatic scan windows, a lower hit probability narrows the
    # delay neighborhood used for each direction on this compact array.
    text = re.sub(r'\bprobMin\s*=\s*[\d.]+;', f'probMin = {scan_min_hit_probability};', text, count=1)
    text=replace_group(text,'spatialfilters','(',
        '({ direction = (0.,0.,1.); angle = (%.3f,%.3f); },'
        '{ direction = (0.,0.,-1.); angle = (%.3f,%.3f); })'%(90-low,91-low,90+high,92+high))
    # ReSpeaker's default potential-energy priors are too high for this small
    # four-channel array; these are array-level priors, never source positions.
    text=replace_group(text,'active','(',
        '({ weight = 0.5; mu = 0.10; sigma2 = 0.0004; },'
        '{ weight = 0.5; mu = 0.30; sigma2 = 0.0025; })')
    text=replace_group(text,'inactive','(',
        '({ weight = 1.0; mu = 0.025; sigma2 = 0.0001; })')
    text=replace_group(text,'N_inactive','(','('+','.join(['150']*max_sources)+')')
    potential_format='json' if potential_interface is not None else 'undefined'
    text=replace_group(text,'potential','{','{ format = "'+potential_format+'"; interface: '+(potential_interface or interface('blackhole'))+'; }')
    text=replace_group(text,'tracked','{','{ format = "json"; interface: '+track_interface+'; }')
    text=re.sub(r'mode_sep\s*=\s*"dds";',f'mode_sep = "{separation}";',text)
    text=text.replace('gain_pf = 10.0;','gain_pf = 1.0;')
    text=replace_group(text,'separated','{','{ fS = 48000; hopSize = 512; nBits = 16; interface: '+separated_interface+'; }')
    text=replace_group(text,'postfiltered','{','{ fS = 48000; hopSize = 512; nBits = 16; gain = 1.0; interface: '+postfiltered_interface+'; }')
    return '# AcousticEye: synchronized 48 kHz raw PCM; unmodified ODAS DSP.\n'+text


def file_config(directory,raw_file,separation='dgss'):
    directory=Path(directory).resolve()
    return make_config(interface('file',path=Path(raw_file).resolve().as_posix()),
        interface('file',path=(directory/'tracks.json').as_posix()),
        interface('file',path=(directory/'separated.raw').as_posix()),
        interface('file',path=(directory/'postfiltered.raw').as_posix()),
        interface('file',path=(directory/'potentials.json').as_posix()),separation=separation)
