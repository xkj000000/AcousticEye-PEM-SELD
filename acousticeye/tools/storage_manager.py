"""Bounded retention for explicitly registered AcousticEye recordings only."""
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import os
import shutil
import sqlite3
import threading
import time
import wave

from fault_pipeline import atomic_json

FS = 48000


@dataclass
class StorageConfig:
    enabled: bool = True
    auto_delete_enabled: bool = True
    raw_cache_seconds: float = 60
    normal_retention_seconds: float = 600
    fault_retention_days: float = 7
    unreviewed_retention_hours: float = 24
    unreviewed_max_gb: float = 1
    max_total_gb: float = 10
    min_free_gb: float = 5
    cleanup_interval_seconds: float = 60
    save_full_raw: bool = False
    save_continuous_audio: bool = False
    save_full_direction_tracks: bool = False
    log_rotate_mb: float = 8
    log_backups: int = 3

    def __post_init__(self):
        for name in ('enabled','auto_delete_enabled','save_full_raw','save_continuous_audio','save_full_direction_tracks'):
            if type(getattr(self,name)) is not bool:
                raise ValueError(name+' must be boolean')
        for name in ('raw_cache_seconds','normal_retention_seconds','fault_retention_days',
                     'unreviewed_retention_hours','unreviewed_max_gb','max_total_gb',
                     'cleanup_interval_seconds','log_rotate_mb'):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError(name+' must be finite and positive')
        if type(self.min_free_gb) not in (int,float) or not math.isfinite(self.min_free_gb) or self.min_free_gb<0:
            raise ValueError('min_free_gb must be finite and nonnegative')
        if not 1<=self.raw_cache_seconds<=600 or not 1<=self.cleanup_interval_seconds<=3600:
            raise ValueError('raw cache/cleanup interval out of bounds')
        if self.unreviewed_max_gb>self.max_total_gb:
            raise ValueError('unreviewed quota cannot exceed total quota')
        if type(self.log_backups) is not int or not 1<=self.log_backups<=10:
            raise ValueError('log_backups must be 1..10')


class RawAudioRing:
    def __init__(self, seconds=60):
        self.capacity=round(seconds*FS)
        self.blocks=deque()
        self.lock=threading.Lock()

    def append(self, index, data, gap=False):
        if len(data)%8:
            raise ValueError('raw PCM must contain whole four-channel frames')
        end=index+len(data)//8
        with self.lock:
            if self.blocks and self.blocks[-1][0]+len(self.blocks[-1][1])//8!=index:
                raise ValueError('raw cache requires a contiguous sample clock')
            self.blocks.append((index,bytes(data),gap))
            cutoff=end-self.capacity
            while self.blocks and self.blocks[0][0]+len(self.blocks[0][1])//8<=cutoff:
                self.blocks.popleft()
            if self.blocks and self.blocks[0][0]<cutoff:
                begin,pcm,gap=self.blocks.popleft()
                self.blocks.appendleft((cutoff,pcm[(cutoff-begin)*8:],gap))

    def snapshot(self, start=None, end=None):
        with self.lock:
            if not self.blocks:
                return None
            first=self.blocks[0][0]
            last=self.blocks[-1][0]+len(self.blocks[-1][1])//8
            requested_start=first if start is None else start
            requested_end=last if end is None else end
            begin=max(first,requested_start);finish=min(last,requested_end)
            if finish<=begin:
                return None
            chunks=[];missing=0
            for index,data,gap in self.blocks:
                a=max(begin,index);b=min(finish,index+len(data)//8)
                if b>a:
                    chunks.append(data[(a-index)*8:(b-index)*8])
                    if gap:missing+=b-a
            return b''.join(chunks),dict(start_sample=begin,end_sample=finish,
                requested_start_sample=requested_start,requested_end_sample=requested_end,
                missing_samples=missing,clipped=begin!=requested_start or finish!=requested_end)


class RotatingLog:
    def __init__(self, path, max_bytes, backups):
        self.path=Path(path)
        self.max_bytes=max_bytes;self.backups=backups
        self.handle=self.path.open('a',encoding='utf-8',buffering=1)
        self.size=self.path.stat().st_size

    @property
    def paths(self):
        return [self.path]+[self.path.with_name(self.path.stem+'.%d'%i+self.path.suffix)
                            for i in range(1,self.backups+1)]

    @property
    def closed(self):
        return self.handle.closed

    def write(self,text):
        encoded_size=len(text.encode('utf-8'))
        if self.size and self.size+encoded_size>self.max_bytes:
            self.handle.close()
            paths=self.paths
            # These paths were generated for this exact log, not discovered by glob.
            for path in paths:
                for ancestor in (path,*path.parents):
                    if ancestor.is_symlink() or (hasattr(ancestor,'is_junction') and ancestor.is_junction()):
                        raise RuntimeError('log path became a link')
            if paths[-1].exists():paths[-1].unlink()
            for i in range(self.backups-1,0,-1):
                if paths[i].exists():os.replace(paths[i],paths[i+1])
            if self.path.exists():os.replace(self.path,paths[1])
            self.handle=self.path.open('w',encoding='utf-8',buffering=1)
            self.size=0
        result=self.handle.write(text);self.size+=encoded_size
        return result

    def flush(self):self.handle.flush()
    def close(self):self.handle.close()


class StorageManager:
    def __init__(self, root, config=None, *, start_worker=True, disk_usage=None):
        self.config=config or StorageConfig()
        self.root=Path(root).absolute()
        self.root.mkdir(parents=True,exist_ok=True)
        if self.root.resolve()!=self.root or self._is_link(self.root):
            raise ValueError('storage root must be a real directory, not a link')
        self.managed=self.root/'managed';self.managed.mkdir(exist_ok=True)
        self.control=self.root/'.storage';self.control.mkdir(exist_ok=True)
        if self._is_link(self.managed) or self._is_link(self.control):
            raise ValueError('managed/control directory cannot be a link')
        control_names=['manager.lock','catalog.sqlite','catalog.sqlite-wal','catalog.sqlite-shm',
                       'config.json','config.json.tmp','status.json','status.json.tmp','cleanup.jsonl']
        control_names+=['cleanup.%d.jsonl'%i for i in range(1,self.config.log_backups+1)]
        if any(self._is_link(self.control/name) for name in control_names):
            raise ValueError('storage control files cannot be links')
        self.lockfile=(self.control/'manager.lock').open('a+b')
        if self.lockfile.tell()==0:
            self.lockfile.write(b'0');self.lockfile.flush()
        self.lockfile.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.lockfile.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.lockfile.close()
            raise RuntimeError('此录音目录已有存储管理进程，请先关闭另一个接收器') from None
        self.lock=threading.RLock()
        self.db=sqlite3.connect(self.control/'catalog.sqlite',check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS artifacts (
          id TEXT PRIMARY KEY, session TEXT, kind TEXT, status TEXT,
          source INTEGER, start INTEGER, end INTEGER, analysis_start INTEGER, analysis_end INTEGER,
          created REAL, updated REAL, active INTEGER, paths TEXT);
        CREATE INDEX IF NOT EXISTS artifact_source ON artifacts(session,source);
        CREATE TABLE IF NOT EXISTS verdicts (
          id TEXT PRIMARY KEY, session TEXT, source INTEGER, start INTEGER, end INTEGER,
          fault INTEGER, created REAL);
        CREATE INDEX IF NOT EXISTS verdict_source ON verdicts(session,source,start,end);
        CREATE INDEX IF NOT EXISTS verdict_age ON verdicts(fault,created);
        CREATE TABLE IF NOT EXISTS artifact_files (path TEXT PRIMARY KEY, owner TEXT);
        CREATE INDEX IF NOT EXISTS file_owner ON artifact_files(owner);
        ''')
        for key,paths in self.db.execute('SELECT id,paths FROM artifacts').fetchall():
            self.db.executemany('INSERT OR IGNORE INTO artifact_files VALUES (?,?)',
                                [(path,key) for path in json.loads(paths)])
        self.db.execute("UPDATE artifacts SET updated=CASE WHEN active=1 OR status='pending' THEN ? ELSE updated END,active=0,status=CASE WHEN status='pending' THEN 'unreviewed' ELSE status END",(time.time(),))
        self.db.commit()
        self.audit=RotatingLog(self.control/'cleanup.jsonl',round(self.config.log_rotate_mb*1e6),self.config.log_backups)
        self.stop=threading.Event();self.thread=None;self.blocked=None;self.error=None;self.closed=False
        self.disk_usage=disk_usage or shutil.disk_usage
        self.last_status={}
        atomic_json(self.control/'config.json',asdict(self.config))
        self.maintain()
        if start_worker:
            self.thread=threading.Thread(target=self._run,name='storage-cleanup',daemon=True)
            self.thread.start()

    @staticmethod
    def _is_link(path):
        return path.is_symlink() or (hasattr(path,'is_junction') and path.is_junction())

    def safe_path(self,path):
        path=Path(path).absolute()
        if not path.is_relative_to(self.managed) or path==self.managed:
            raise ValueError('cleanup path is outside the managed recording tree')
        current=path
        while current!=self.root:
            if self._is_link(current):raise ValueError('cleanup refused a linked path')
            current=current.parent
        if path.resolve()!=path:raise ValueError('cleanup path does not resolve inside storage')
        return path

    def session_key(self,folder):
        return self.safe_path(folder).relative_to(self.root).as_posix()

    def new_session_folder(self,name):
        self.ensure_writable()
        folder=self.managed/name
        self.safe_path(folder)
        folder.mkdir(parents=True,exist_ok=False)
        return folder

    def event(self,kind,**fields):
        self.audit.write(json.dumps(dict(event=kind,utc=time.time(),**fields),ensure_ascii=False)+'\n')

    def register(self,identifier,folder,kind,paths,*,status='unreviewed',source=None,
                 start=None,end=None,analysis_start=None,analysis_end=None,active=False):
        relative=[self.safe_path(p).relative_to(self.root).as_posix() for p in paths]
        now=time.time();session=self.session_key(folder)
        with self.lock:
            for path in relative:
                owner=self.db.execute('SELECT owner FROM artifact_files WHERE path=?',(path,)).fetchone()
                if owner and owner[0]!=identifier:raise ValueError('recording file already has a different owner')
            self.db.execute('INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (identifier,session,kind,status,source,start,end,analysis_start,analysis_end,
                 now,now,int(active),json.dumps(relative)))
            self.db.execute('DELETE FROM artifact_files WHERE owner=?',(identifier,))
            self.db.executemany('INSERT INTO artifact_files VALUES (?,?)',[(path,identifier) for path in relative])
            if kind=='event':self._classify_event(identifier)
            self.db.commit()

    def release(self,identifier):
        with self.lock:
            self.db.execute('UPDATE artifacts SET active=0 WHERE id=?',(identifier,))
            self.db.commit()

    def track_result(self,folder,path,identifier=None):
        """Attach alternate result filenames without creating overlapping owners."""
        relative=self.safe_path(path).relative_to(self.root).as_posix()
        session=self.session_key(folder)
        with self.lock:
            owner=self.db.execute('SELECT owner FROM artifact_files WHERE path=?',(relative,)).fetchone()
            if owner:
                key=owner[0]
                self.db.execute('UPDATE artifacts SET active=1 WHERE id=?',(key,))
                self.db.commit();return key
            row=self.db.execute('SELECT paths FROM artifacts WHERE session=? AND id=?',(session,identifier)).fetchone()
            if row:
                updated=json.loads(row[0])+[relative]
                self.db.execute('UPDATE artifacts SET paths=?,active=1 WHERE id=?',(json.dumps(updated),identifier))
                self.db.execute('INSERT INTO artifact_files VALUES (?,?)',(relative,identifier))
                self.db.commit();return identifier
            key='result:'+relative
            self.register(key,folder,'rejected_result',[path],active=True)
            return key

    def log(self,path,folder):
        path=self.safe_path(path)
        result=RotatingLog(path,round(self.config.log_rotate_mb*1e6),self.config.log_backups)
        self.register('log:'+path.relative_to(self.root).as_posix(),folder,'log',result.paths,active=True)
        return result

    def _classify_event(self,identifier):
        row=self.db.execute('SELECT session,source,start,end,analysis_start,analysis_end,status FROM artifacts WHERE id=?',(identifier,)).fetchone()
        if not row:return
        session,source,start,end,a,b,status=row
        verdicts=self.db.execute('SELECT start,end,fault FROM verdicts WHERE session=? AND source=? AND end>? AND start<?',
                                (session,source,start,end)).fetchall()
        if status=='fault':return
        if any(v[2] for v in verdicts):
            self.db.execute("UPDATE artifacts SET status='fault',updated=? WHERE id=?",(time.time(),identifier));return
        if a is None or b is None or b<=a:return
        cursor=a
        for begin,finish,_ in sorted(verdicts):
            if begin>cursor:break
            cursor=max(cursor,finish)
        if cursor>=b and status!='normal':self.db.execute("UPDATE artifacts SET status='normal',updated=? WHERE id=?",(time.time(),identifier))

    def record_verdict(self,folder,request,result):
        session=self.session_key(folder);identifier=request['segment_id'];now=time.time()
        status=('unreviewed' if result.get('test_result') else 'fault' if result['is_fault'] else
                'unreviewed' if request['missing_samples'] else 'normal')
        with self.lock:
            self.db.execute("UPDATE artifacts SET status=?,updated=? WHERE id=? AND status<>'fault'",(status,now,identifier))
            if status!='unreviewed':
                self.db.execute('INSERT OR IGNORE INTO verdicts VALUES (?,?,?,?,?,?,?)',
                    (identifier,session,request['source_id'],request['start_sample'],request['end_sample'],int(result['is_fault']),now))
                for (key,) in self.db.execute("SELECT id FROM artifacts WHERE session=? AND source=? AND kind='event'",
                                             (session,request['source_id'])).fetchall():self._classify_event(key)
            if status=='fault':
                self.db.execute("UPDATE artifacts SET status='fault',updated=? WHERE session=? AND kind IN ('metadata','log') AND status<>'fault'",(now,session))
            self.db.commit()

    def mark_unreviewed(self,identifier,reason):
        with self.lock:
            self.db.execute("UPDATE artifacts SET status='unreviewed',updated=? WHERE id=? AND status='pending'",(time.time(),identifier))
            self.db.commit()
            self.event('unreviewed',id=identifier,reason=reason)

    def close_session(self,folder):
        with self.lock:
            self.db.execute("UPDATE artifacts SET updated=CASE WHEN active=1 OR status='pending' THEN ? ELSE updated END,active=0,status=CASE WHEN status='pending' THEN 'unreviewed' ELSE status END WHERE session=?",
                            (time.time(),self.session_key(folder)));self.db.commit()

    def save_raw(self,folder,name,snapshot,*,fault=False):
        if snapshot is None:
            with self.lock:self.event('raw_context_unavailable',session=self.session_key(folder),name=name)
            return
        data,metadata=snapshot
        path=self.safe_path(Path(folder)/'raw_context'/(name+'.wav'))
        path.parent.mkdir(parents=True,exist_ok=True)
        meta=path.with_suffix('.json');temp=path.with_suffix('.wav.tmp')
        identifier='raw:'+path.relative_to(self.root).as_posix()
        owned=[path,meta,temp,meta.with_suffix('.json.tmp')]
        self.register(identifier,folder,'raw_context',owned,status='fault' if fault else 'unreviewed',active=True)
        with wave.open(str(temp),'wb') as f:
            f.setnchannels(4);f.setsampwidth(2);f.setframerate(FS);f.writeframes(data)
        os.replace(temp,path)
        atomic_json(meta,dict(metadata,sample_rate=FS,channels=4,sample_width_bytes=2,
                             reason='fault_evidence' if fault else 'last_raw_cache'))
        self.register(identifier,folder,'raw_context',owned,status='fault' if fault else 'unreviewed')

    def _usage(self):
        total=0
        for directory,dirs,files in os.walk(self.root,followlinks=False):
            dirs[:]=[d for d in dirs if not self._is_link(Path(directory)/d)]
            for name in files:
                path=Path(directory)/name
                try:
                    if not self._is_link(path):total+=path.stat().st_size
                except FileNotFoundError:pass
        return total

    def _bytes(self,paths):
        size=0
        for item in json.loads(paths):
            path=self.safe_path(self.root/item)
            try:size+=path.stat().st_size
            except FileNotFoundError:pass
        return size

    def _delete(self,row,reason):
        identifier,_,_,status,_,_,_,active,paths=row
        if not self.config.auto_delete_enabled or active or status=='pending':return 0
        files=[self.safe_path(self.root/item) for item in json.loads(paths)]
        size=0
        for path in files:
            try:
                if path.is_dir():raise ValueError('only registered files may be deleted')
                size+=path.stat().st_size
                path.unlink()
            except FileNotFoundError:pass
        self.db.execute('DELETE FROM artifacts WHERE id=?',(identifier,))
        self.db.execute('DELETE FROM artifact_files WHERE owner=?',(identifier,))
        self.event('deleted',id=identifier,status=status,reason=reason,bytes=size,
                   files=[str(p.relative_to(self.root)) for p in files])
        for path in files:
            parent=path.parent
            while parent!=self.managed and parent.is_relative_to(self.managed):
                try:parent.rmdir()
                except OSError:break
                parent=parent.parent
        return size

    def maintain(self,now=None):
        now=time.time() if now is None else now
        with self.lock:
            rows=self.db.execute('SELECT id,session,kind,status,created,updated,source,active,paths FROM artifacts ORDER BY updated,id').fetchall()
            lifetimes={'normal':self.config.normal_retention_seconds,
                       'fault':self.config.fault_retention_days*86400,
                       'unreviewed':self.config.unreviewed_retention_hours*3600} if self.config.auto_delete_enabled else {}
            deleted=0;remaining=[]
            for row in rows:
                if not row[7] and row[3] in lifetimes and now-row[5]>=lifetimes[row[3]]:
                    deleted+=self._delete(row,'retention_expired_'+row[3])
                else:remaining.append(row)
            unknown=sum(self._bytes(r[8]) for r in remaining if r[3]=='unreviewed' and not r[7])
            survivors=[]
            for row in remaining:
                if self.config.auto_delete_enabled and unknown>self.config.unreviewed_max_gb*1e9 and row[3]=='unreviewed' and not row[7]:
                    freed=self._delete(row,'unreviewed_quota');deleted+=freed;unknown-=freed
                else:survivors.append(row)
            usage=self._usage();free=self.disk_usage(self.root).free
            for row in sorted(survivors,key=lambda r:({'normal':0,'unreviewed':1,'fault':2}.get(r[3],3),r[5],r[0])):
                if not self.config.auto_delete_enabled:break
                if usage<=self.config.max_total_gb*1e9 and free>=self.config.min_free_gb*1e9:break
                if row[7] or row[3]=='pending':continue
                freed=self._delete(row,'capacity_pressure_'+row[3]);deleted+=freed;usage-=freed;free+=freed
            self.blocked=('录音空间达到上限或剩余空间低于保护值，已停止采集；保留已有录音，请手动管理空间'
                          if usage>self.config.max_total_gb*1e9 or free<self.config.min_free_gb*1e9 else None)
            if self.config.auto_delete_enabled:
                self.db.execute('DELETE FROM verdicts WHERE fault=0 AND created<?',
                                (now-max(600,self.config.normal_retention_seconds),))
                self.db.execute('DELETE FROM verdicts WHERE fault=1 AND created<?',(now-self.config.fault_retention_days*86400,))
            self.db.commit()
            counts=dict(self.db.execute('SELECT status,count(*) FROM artifacts GROUP BY status').fetchall())
            self.last_status=dict(checked_at=now,recordings_bytes=usage,disk_free_bytes=free,
                deleted_bytes=deleted,auto_delete_enabled=self.config.auto_delete_enabled,counts=counts,blocked=self.blocked,error=self.error,
                scope=str(self.managed),legacy_policy='counted_but_never_deleted')
            atomic_json(self.control/'status.json',self.last_status)
            self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            return self.last_status

    def ensure_writable(self):
        if self.error:raise RuntimeError('存储管理失败: '+self.error)
        if self.blocked:raise RuntimeError(self.blocked)

    def _run(self):
        while not self.stop.wait(self.config.cleanup_interval_seconds):
            try:self.maintain()
            except Exception as error:
                self.error=repr(error);self.blocked='存储清理失败，已停止采集以保护数据'

    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        if self.thread:
            self.thread.join(timeout=15)
            if self.thread.is_alive():raise RuntimeError('storage cleanup did not stop')
        try:
            if not self.error:self.maintain()
        finally:
            self.audit.close();self.db.close()
            if os.name=='nt':
                import msvcrt
                self.lockfile.seek(0);msvcrt.locking(self.lockfile.fileno(),msvcrt.LK_UNLCK,1)
            self.lockfile.close()
