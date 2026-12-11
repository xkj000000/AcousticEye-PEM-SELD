"""Prepare a build copy of pinned ODAS; preserve all DSP source unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def replace_function(source,name,body):
    matches=list(re.finditer(r'\b'+re.escape(name)+r'\s*\([^;]*?\)\s*\{',source))
    if len(matches)!=1:raise RuntimeError('Expected exactly one function '+name)
    brace=matches[0].end()-1;depth=1;end=brace+1
    while depth:
        if source[end]=='{':depth+=1
        if source[end]=='}':depth-=1
        end+=1
    return source[:brace+1]+'\n'+body+'\n'+source[end-1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT/'build_odas')
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    lock=json.loads((ROOT/'native/odas/upstream.lock.json').read_text())
    upstream=ROOT/lock['source_directory']
    original=ROOT.parent.parent/'AcousticEye'/lock['source_directory']
    if not (upstream/'.git').exists() and (original/'.git').exists():
        upstream=original
    target=build_dir/'source'
    if not upstream.exists():
        upstream.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone',lock['project'],str(upstream)],check=True)
        subprocess.run(['git','-C',str(upstream),'checkout','--detach',lock['commit']],check=True)
    commit=subprocess.check_output(['git','-c',f'safe.directory={upstream.as_posix()}','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    if commit!=lock['commit']:raise RuntimeError('ODAS commit differs from lock file')
    shutil.copytree(upstream,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.git'))
    header=target/'include/odas/source/src_hops.h'
    code=header.read_text()
    code=code.replace('#include <alsa/asoundlib.h>','typedef void snd_pcm_t;')
    code=code.replace('#include <pulse/simple.h>','typedef void pa_simple;\ntypedef struct { int reserved; } pa_sample_spec;\ntypedef struct { int reserved; } pa_channel_map;')
    code=code.replace('#include <pulse/error.h>','')
    header.write_text(code)
    for path in [header,*list((target/'include/odas/sink').glob('*.h'))]:
        code=path.read_text();code=re.sub(r'\bint sid;', 'SOCKET sid;',code);path.write_text(code)
    path=target/'src/source/src_hops.c';code=path.read_text()
    for suffix in ('open_interface_soundcard','open_interface_pulseaudio','process_interface_soundcard','process_interface_pulseaudio'):
        code=replace_function(code,'src_hops_'+suffix,'    fprintf(stderr,"This build accepts synchronized PCM files or TCP, not local ALSA/PulseAudio devices.\\n");\n    exit(EXIT_FAILURE);')
    for suffix in ('close_interface_soundcard','close_interface_pulseaudio'):
        code=replace_function(code,'src_hops_'+suffix,'    (void)obj;')
    path.write_text(code)
    path=target/'demo/odaslive/parameters.c'
    code=replace_function(path.read_text(),'parameters_pa_channel_map_config','    fprintf(stderr,"PulseAudio is not enabled in this Windows file/TCP build.\\n");\n    exit(EXIT_FAILURE);')
    path.write_text(code)
    path=target/'demo/odaslive/main.c';code=path.read_text()
    needle='int main(int argc, char * argv[]) {'
    if code.count(needle)!=1:raise RuntimeError('Unexpected upstream main')
    path.write_text(code.replace(needle,needle+'\n        odas_windows_init();'))
    changed=[];core_checked=0
    for path in upstream.rglob('*'):
        if not path.is_file() or '.git' in path.relative_to(upstream).parts:continue
        rel=path.relative_to(upstream);copy=target/rel
        same=hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256(copy.read_bytes()).digest()
        if not same:changed.append(rel.as_posix())
        if rel.parts[0]=='src' and rel.as_posix()!='src/source/src_hops.c':
            if not same:raise RuntimeError('DSP or unrelated source changed: '+str(rel))
            core_checked+=1
    report=dict(upstream_commit=commit,modified_files=changed,unchanged_non_io_c_sources=core_checked)
    (build_dir/'port_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
