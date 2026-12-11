"""Install checksum-verified native MSYS2 UCRT packages in this project only.

No package scripts, registry changes, services, or global PATH modifications.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
BASE='https://repo.msys2.org/mingw/ucrt64/'
CACHE=ROOT/'external/downloads';DEST=ROOT/'external/odas-toolchain'
PREFIX='mingw-w64-ucrt-x86_64-'


def download(url,path):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=45) as response,path.with_suffix(path.suffix+'.part').open('wb') as target:
                while block:=response.read(1024*1024):target.write(block)
            path.with_suffix(path.suffix+'.part').replace(path)
            return
        except Exception:
            if attempt==2:raise


def resolve_packages():
    pinned=ROOT/'native/odas/toolchain.lock.json'
    if pinned.exists():
        return json.loads(pinned.read_text())
    database=CACHE/'ucrt64.db'
    if not database.exists():download(BASE+'ucrt64.db',database)
    packages={};provides={}
    with tarfile.open(database,'r:*') as archive:
        for member in archive:
            if not member.name.endswith('/desc'):continue
            text=archive.extractfile(member).read().decode()
            fields={m.group(1):m.group(2).strip().splitlines() for m in re.finditer(r'%([^%]+)%\n(.*?)(?=\n%|\Z)',text,re.S)}
            name=fields['NAME'][0];packages[name]=fields
            for item in fields.get('PROVIDES',[]):provides[re.split('[<>=]',item)[0]]=name
    chosen=set()
    def require(name):
        name=re.split('[<>=]',name)[0]
        name=name if name in packages else provides.get(name,name)
        if name in chosen:return
        if name not in packages:raise RuntimeError('Unresolved dependency '+name)
        chosen.add(name)
        for dependency in packages[name].get('DEPENDS',[]):require(dependency)
    for name in ('gcc','fftw','libconfig','winpthreads'):require(PREFIX+name)
    return [dict(name=n,version=packages[n]['VERSION'][0],file=packages[n]['FILENAME'][0],
        sha256=packages[n]['SHA256SUM'][0],source=BASE+packages[n]['FILENAME'][0]) for n in sorted(chosen)]


def main():
    CACHE.mkdir(parents=True,exist_ok=True);DEST.mkdir(parents=True,exist_ok=True)
    packages=resolve_packages()
    print('Pinned native packages:',len(packages),flush=True)
    def acquire(info):
        name=info['name'];path=CACHE/info['file'];expected=info['sha256']
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            print('Downloading',name,flush=True);download(info['source'],path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise RuntimeError('Checksum failed: '+name)
        return name,path,info
    lock=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name,path,info in pool.map(acquire,packages):
            print('Extracting',name,flush=True)
            with tarfile.open(path,'r:*') as archive:
                members=[m for m in archive.getmembers() if m.name.startswith('ucrt64/')]
                archive.extractall(DEST,members=members,filter='data')
            lock.append(info)
    (DEST/'packages.lock.json').write_text(json.dumps(lock,indent=2))
    print('Native ODAS toolchain ready:',DEST/'ucrt64',flush=True)


if __name__=='__main__':main()
