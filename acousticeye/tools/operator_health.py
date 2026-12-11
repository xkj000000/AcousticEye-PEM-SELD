"""Read-only host checks; never opens a board connection or runs cleanup."""
from importlib import metadata
import json
from pathlib import Path
import platform
import shutil
import time

from fault_pipeline import PipelineConfig
from storage_manager import StorageConfig
from wifi_transport import load_wifi_config, wifi_config_path


def system_health(root, version=''):
    root=Path(root)
    checks=[]
    def check(key,label,operation):
        try:
            operation()
            checks.append(dict(key=key,label=label,state='ready'))
        except (OSError,ValueError,TypeError,KeyError) as error:
            checks.append(dict(key=key,label=label,state='attention',detail=str(error)))
    check('wifi','Wi-Fi 配置',lambda:load_wifi_config(wifi_config_path(root)))
    check('storage','录音与清理设置',lambda:StorageConfig(**json.loads((root/'learned_storage_config.json').read_text(encoding='utf-8'))))
    for name,title in [('learned_fault_pipeline_config.json','通用诊断参数'),('bearing_fault_pipeline_config.json','轴承联调参数')]:
        check(name,title,lambda name=name:PipelineConfig(**json.loads((root/name).read_text(encoding='utf-8'))))
    def bridge():
        if not (root.parent/'bridge/monitor.py').is_file():raise ValueError('检测程序不存在')
    check('detector','检测程序',bridge)
    dependencies=[]
    for name in ('numpy','scipy','soundfile','pyserial','torch'):
        try:dependencies.append(dict(name=name,version=metadata.version(name),state='ready'))
        except metadata.PackageNotFoundError:dependencies.append(dict(name=name,version=None,state='missing'))
    usage=shutil.disk_usage(root)
    storage={}
    try:storage=json.loads((root/'recordings/.storage/status.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):pass
    managed=root/'recordings/managed'
    count=sum(p.is_dir() and not p.is_symlink() for p in managed.iterdir()) if managed.is_dir() else 0
    return dict(checked_at=time.time(),version=version,project=str(root.parent),python=platform.python_version(),
                checks=checks,dependencies=dependencies,session_count=count,
                disk=dict(free_bytes=usage.free,total_bytes=usage.total,recordings_bytes=storage.get('recordings_bytes')),
                state='ready' if all(row['state']=='ready' for row in checks) else 'attention',
                scope='host_configuration')
