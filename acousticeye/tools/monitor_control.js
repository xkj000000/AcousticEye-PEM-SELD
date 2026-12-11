(() => {
  const element = id => document.getElementById(id);
  const [dataset, model, sources] = ['controlDataset', 'controlModel', 'controlSources'].map(element);
  const calibration = element('controlCalibration');
  const [connect, record, disconnect] = ['connectMonitor', 'recordMonitor', 'disconnectMonitor'].map(element);
  const [wifi, port, name, password] = ['wifiSetup', 'wifiPort', 'wifiName', 'wifiPassword'].map(element);
  const storageFields=[['normalRetention','normal_retention_seconds',60],['faultRetention','fault_retention_days',1],
    ['reviewRetention','unreviewed_retention_hours',1],['reviewQuota','unreviewed_max_gb',1],
    ['storageQuota','max_total_gb',1],['storageFree','min_free_gb',1]];
  let storageDirty=false,storageError='',storageNotice='';
  let indicatorDirty=false,indicatorError='',indicatorNotice='';
  let state, busy = false, refreshing = false, revision = 0;
  let controlError = '', wifiError = '', serviceError = '', wifiNotice = '', wifiOperation = '';

  function message(id, text, error = false) {
    const node = element(id);
    node.textContent = text || '';
    node.hidden = !text;
    node.classList.toggle('error', Boolean(text) && error);
  }

  function syncModels() {
    const airOnly = ['Industrial','BearingPlayback','JointAirCompressor','RobustAirCompressor'];
    const disabled = dataset.value !== 'AirCompressor';
    for (const option of model.options) option.disabled = disabled && airOnly.includes(option.value);
    if (disabled && airOnly.includes(model.value)) model.value = 'Ensemble';
  }

  function render() {
    window.workbench.control(state,serviceError);
    window.operatorConsole.control(state,serviceError,busy);
    const active = state && !['idle', 'failed'].includes(state.state);
    const configuring = state?.configuring;
    const pending = state?.pending;
    const labels = {idle:'监测未启动', connecting:'正在加载模型并连接板子', ready:'已连接，等待开始检测',
      recording:'持续检测中', saving:'正在保存录音', failed:'监测连接失败'};
    const pendingLabels = {probe:'正在读取板端状态','indicator-off':'正在关闭故障指示','indicator-on':'正在启用故障指示',record:'正在开始录音', save:'正在停止并保存', disconnect:'正在断开监测'};
    const label = configuring ? '正在配置 Wi-Fi' : pendingLabels[pending] || labels[state?.state];
    const badge = element('controlStatus');
    badge.textContent = serviceError ? '控制服务暂不可用' : label || '正在读取设备状态…';
    badge.className = 'pill ' + (state?.state === 'failed' || serviceError ? 'bad' :
      configuring || pending || ['connecting', 'saving'].includes(state?.state) ? 'wait' : active ? 'good' : '');

    const unavailable = !state || busy || Boolean(serviceError);
    for (const field of [dataset, model, sources, calibration]) field.disabled = unavailable || active || configuring;
    connect.textContent='连接设备';
    connect.hidden = active;
    connect.disabled = !state?.wifi || unavailable || configuring || (model.value==='BearingPlayback'&&Boolean(calibration.files[0]));
    element('clearCalibration').disabled=unavailable||active||configuring||!calibration.files.length;
    record.hidden = !active || state.state === 'connecting';
    record.disabled = unavailable || Boolean(pending) || !['ready', 'recording'].includes(state?.state);
    record.textContent = pending === 'save' || state?.state === 'saving' ? '正在保存…' :
      state?.state === 'recording' ? '停止并保存' : '开始检测';
    disconnect.hidden = !active;
    disconnect.disabled = unavailable || pending === 'disconnect';
    const actionError = serviceError || controlError || state?.error;
    const referenceMode = model.value === 'BearingPlayback';
    const calibrated = active ? state.settings?.site_calibrated : Boolean(calibration.files[0]);
    const lampHint = referenceMode ? '亮灯依据：故障声匹配成功，并取得当前可信方向后指示；方位未确认时不沿用旧灯位。' : calibrated ?
      '亮灯依据：故障通过现场校准确认、方向稳定且结果未过期。' :
      '当前亮灯条件尚未满足：普通诊断需要现场校准确认。模型提示会继续显示。';
    message('controlMessage', actionError, Boolean(actionError));
    message('lampPolicy', lampHint);

    const storageLocked=unavailable||active||configuring||!state?.storage;
    element('autoCleanup').disabled=storageLocked;
    element('saveStorage').disabled=storageLocked;
    for(const [id] of storageFields)element(id).disabled=storageLocked||!element('autoCleanup').checked;
    const storage=state?.storage;
    const draft=element('autoCleanup').checked;
    element('storagePolicy').textContent=!storage?'正在读取保存规则…':
      (storageDirty?'未保存：':'')+(draft?
        '自动清理开启；正常 '+element('normalRetention').value+' 分钟、故障 '+element('faultRetention').value+' 天、待复核 '+element('reviewRetention').value+' 小时，超出容量也会清理旧记录。':
        '自动清理关闭；不按期限或容量删除已有录音，达到空间保护阈值时停止采集。');
    const storageProblem=storageError||state?.storage_error;
    message('storageMessage',storageProblem||storageNotice||(active?
      '正在监测。修改前请先停止并断开监测。':'保存后，下次连接监测生效。'),Boolean(storageProblem));

    const indicatorLocked=unavailable||active||configuring||!state?.indicator;
    for(const id of ['indicatorDefault','indicatorOffset','saveIndicator'])element(id).disabled=indicatorLocked;
    message('indicatorSettingsMessage',indicatorError||state?.indicator_error||indicatorNotice||
      (active?'默认设置请在停止并断开后修改；本次指示可在设备调试页切换。':'保存后下次连接生效。'),Boolean(indicatorError||state?.indicator_error));

    const network = state?.wifi;
    element('wifiInfo').textContent = network ? [network.ssid || '已保存', network.host].join(' · ') :
      state ? '尚未配置' : '正在读取…';
    const setupDisabled = unavailable || active || configuring;
    for (const control of [port, name, password, element('scanWifiPorts'), element('saveWifi')])
      control.disabled = setupDisabled;
    element('refreshWifiIp').disabled = setupDisabled || !network;
    const error = wifiError || state?.wifi_error;
    const explanation = error?.includes('WIFI_STOP_AND_USE_USB') ?
      '板子还在录音，请先停止录音。若网页没有正在录音的场次，按一下板子的 BOOT 键结束板端录音，再点击「配置 Wi-Fi」。' : error;
    message('wifiMessage', explanation || (configuring ? '正在等待板子接入 Wi-Fi，最多约 40 秒。' : wifiNotice), Boolean(error));
  }

  function update(next) {
    serviceError = '';
    if (wifiOperation && !next.configuring) {
      if (!next.wifi_error) {
        if (wifiOperation === 'configure-wifi') password.value = '';
        wifiNotice = wifiOperation === 'configure-wifi' ? 'Wi-Fi 配置已保存。' : '板子 IP 已刷新。';
      }
      wifiOperation = '';
    }
    if (!state) {
      if (next.wifi?.ssid) name.value = next.wifi.ssid;
      if (!next.wifi || next.wifi_error) wifi.open = true;
    }
    if (next.settings && (!state || !['idle', 'failed'].includes(next.state))) {
      dataset.value = next.settings.dataset;
      model.value = next.settings.model;
      sources.value = String(next.settings.sources ?? 0);
      syncModels();
    }
    if(next.storage&&!storageDirty){
      element('autoCleanup').checked=next.storage.auto_delete_enabled;
      for(const [id,key,scale] of storageFields)element(id).value=String(next.storage[key]/scale);
    }
    if(next.indicator&&!indicatorDirty){
      element('indicatorDefault').checked=next.indicator.enable_fault_led;
      element('indicatorOffset').value=String(next.indicator.indicator_offset_steps);
    }
    const recordingStarted=state&&state.state!=='recording'&&next.state==='recording';
    state = next;
    render();
    if(recordingStarted)document.dispatchEvent(new Event('acousticeye-recording-started'));
  }

  async function json(url, options) {
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '监测操作失败');
    return result;
  }

  async function refresh() {
    if (refreshing || busy || document.hidden && state) return;
    refreshing = true;
    const started = revision;
    try {
      const next = await json('/api/control');
      if (started === revision) update(next);
    } catch {
      if (started === revision) {
        serviceError = '无法连接本机监测服务，请重新打开声学诊断工作台。';
        render();
      }
    } finally {
      refreshing = false;
    }
  }

  async function send(action, values, forWifi = false) {
    if (busy) return;
    busy = true;
    revision += 1;
    if (forWifi) {
      wifiError = '';
      wifiNotice = '';
    } else controlError = '';
    render();
    try {
      const next = await json('/api/control', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action, ...values})});
      if (forWifi) wifiOperation = action;
      update(next);
    } catch (error) {
      if (forWifi) wifiError = error.message;
      else controlError = error.message;
    } finally {
      busy = false;
      render();
    }
  }

  async function scanPorts() {
    try {
      const {ports} = await json('/api/control/ports');
      const previous = port.value;
      port.replaceChildren(new Option(ports.length ? '自动选择' : '未检测到板子', ''),
        ...ports.map(value => new Option(value, value)));
      port.value = ports.includes(previous) ? previous : ports.length === 1 ? ports[0] : '';
    } catch {
      wifiError = '无法读取板子串口';
      render();
    }
  }

  for(const id of ['autoCleanup',...storageFields.map(row=>row[0])]){
    element(id).addEventListener('input',()=>{storageDirty=true;storageError='';storageNotice='';render();});
  }
  element('storageForm').addEventListener('submit',async event=>{
    event.preventDefault();
    if(busy)return;
    const values={auto_delete_enabled:element('autoCleanup').checked};
    for(const [id,key,scale] of storageFields)values[key]=Number(element(id).value)*scale;
    busy=true;revision++;storageError='';storageNotice='';render();
    try{
      const next=await json('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action:'configure-storage',storage:values})});
      storageDirty=false;update(next);storageNotice='已保存，下次连接监测生效。';
    }catch(error){storageError=error.message;}
    finally{busy=false;render();}
  });

  for(const id of ['indicatorDefault','indicatorOffset'])element(id).addEventListener('input',()=>{
    indicatorDirty=true;indicatorError='';indicatorNotice='';render();
  });
  element('indicatorForm').addEventListener('submit',async event=>{
    event.preventDefault();if(busy)return;
    busy=true;revision++;indicatorError='';indicatorNotice='';render();
    try{
      const next=await json('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({action:'configure-indicator',indicator:{enable_fault_led:element('indicatorDefault').checked,
          indicator_offset_steps:Number(element('indicatorOffset').value)}})});
      indicatorDirty=false;update(next);indicatorNotice='默认指示设置已保存，下次连接生效。';
    }catch(error){indicatorError=error.message;}
    finally{busy=false;render();}
  });
  element('probeDevice').addEventListener('click',()=>send('probe'));
  element('toggleIndicator').addEventListener('click',()=>{
    const enabled=typeof state?.indicator_enabled==='boolean'?state.indicator_enabled:state?.indicator?.enable_fault_led!==false;
    send(enabled?'indicator-off':'indicator-on');
  });

  dataset.addEventListener('change', () => { syncModels(); render(); });
  model.addEventListener('change',render);
  calibration.addEventListener('change',render);
  element('clearCalibration').onclick=()=>{calibration.value='';render();};
  connect.addEventListener('click', async () => {
    const settings = {dataset:dataset.value, model:model.value, sources:Number(sources.value)};
    const file = calibration.files[0];
    if (file) {
      try {
        if (file.size > 64 * 1024) throw new Error();
        settings.calibration = JSON.parse(await file.text());
        if (!settings.calibration || typeof settings.calibration !== 'object' || Array.isArray(settings.calibration))
          throw new Error();
      } catch {
        controlError = '请选择不超过 64 KiB 的现场校准 JSON 文件';
        render();
        return;
      }
    }
    send('connect', settings);
  });
  record.addEventListener('click', () => send(state.state === 'recording' ? 'save' : 'record'));
  disconnect.addEventListener('click', () => send('disconnect'));
  element('scanWifiPorts').addEventListener('click', scanPorts);
  wifi.addEventListener('toggle', () => { if (wifi.open) { element('deviceSettings').open=true; scanPorts(); } });
  element('refreshWifiIp').addEventListener('click', () => send('refresh-ip', {port:port.value}, true));
  element('wifiForm').addEventListener('submit', event => {
    event.preventDefault();
    send('configure-wifi', {port:port.value, ssid:name.value, password:password.value}, true);
  });
  if (new URLSearchParams(location.search).get('setup') === 'wifi') wifi.open = true;
  if(new URLSearchParams(location.search).get('setup')==='storage'){
    element('deviceSettings').open=true;element('storageSetup').open=true;
  }
  if(new URLSearchParams(location.search).get('setup')==='indicator'){
    element('deviceSettings').open=true;element('indicatorSetup').open=true;
  }
  document.addEventListener('visibilitychange', refresh);
  refresh();
  setInterval(refresh, 1200);
})();
