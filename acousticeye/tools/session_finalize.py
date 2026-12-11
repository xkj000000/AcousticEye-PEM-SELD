"""Finish buffered sessions without holding the Wi-Fi receive loop."""
import threading


class ScopedBoardLink:
    def __init__(self,target):self.target=target;self.enabled=True;self.lock=threading.Lock()
    def __getattr__(self,name):return getattr(self.target,name)
    def set_mask(self,*args,**kwargs):
        with self.lock:
            if self.enabled:return self.target.set_mask(*args,**kwargs)
    def deactivate(self):
        with self.lock:self.enabled=False


class SessionFinalizers:
    def __init__(self,max_pending=2):self.max_pending=max_pending;self.jobs=[];self.errors=[]
    def check(self):
        self.jobs=[job for job in self.jobs if job.is_alive()]
        if self.errors:raise RuntimeError('后台保存失败: '+str(self.errors[0])) from self.errors[0]
    def require_capacity(self):
        self.check()
        if len(self.jobs)>=self.max_pending:raise RuntimeError('已有两场录音正在后台保存，请等待保存完成后重新开始')
    def submit(self,session,reason):
        self.require_capacity()
        if getattr(session,'session_link',None):session.session_link.deactivate()
        def close():
            try:session.close(reason)
            except Exception as error:self.errors.append(error)
        job=threading.Thread(target=close,name='buffered-session-save',daemon=True)
        self.jobs.append(job);job.start()
    def close(self):
        for job in self.jobs:
            job.join(timeout=185)
            if job.is_alive():raise RuntimeError('后台保存超时，请检查录音目录')
        self.check()
