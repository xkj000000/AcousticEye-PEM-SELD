'use strict';
window.operatorConsole=(()=>{
  const $=id=>document.getElementById(id);
  const text=(id,value)=>{const e=$(id);if(e.textContent!==String(value))e.textContent=value;};
  const make=(tag,value,cls)=>{const e=document.createElement(tag);if(value!==undefined)e.textContent=value;if(cls)e.className=cls;return e;};
  /* 画布文字的字体栈从 CSS 变量 --sans 读取，与页面其余文字保持一致。
     此前写死的 '11px system-ui' 没有中文字体回退，画中文时会落到系统默认字体。 */
  const canvasFont=px=>{
    const v=getComputedStyle(document.documentElement).getPropertyValue('--sans').trim();
    return px+'px '+(v||'system-ui,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif');
  };
  let control=null,current=null,mode='live',busy=false,controlError='',healthAt=0,healthBusy=false,session='',rowSignature='';
  const traces=new Map(),microphones=[];
  for(const [index,label] of ['右麦 / 1','左麦 / 2','前麦 / 3','后麦 / 4'].entries()){
    const card=make('div',undefined,'microphone-card');
    const name=make('strong',label),level=make('span','等待实时采集'),meter=make('div',undefined,'microphone-meter'),fill=make('i');
    meter.append(fill);const note=make('small','暂无当前通道证据');
    card.append(name,level,meter,note);$('microphoneChannels').append(card);
    microphones.push({card,level,fill,note});
  }
  const stateLabels={idle:'未连接',connecting:'正在连接',ready:'已连接 / 待机',recording:'正在采集',saving:'正在保存',failed:'连接失败'};
  const clock=value=>Number.isFinite(value)?new Date(value*1000).toLocaleTimeString('zh-CN',{hour12:false,timeZone:'Asia/Shanghai'}):'—';
  function scene(){
    const detection=current?.status?.detection;
    if(control?.state==='failed'||controlError)return {state:'unavailable',directions:[],faults:[]};
    if(!current?.status?.live||!detection)return {state:'waiting',directions:[],faults:[]};
    if(!Number.isFinite(detection.updated_at)||Date.now()/1000-detection.updated_at>1.5)return {state:'unavailable',directions:[],faults:[]};
    return detection;
  }
  const modelNames={BearingPlayback:'轴承样本联调',Industrial:'通用工业诊断（验证中）',JointAirCompressor:'联合定位空压机模型',Ensemble:'Ensemble',ImprovedConvLSTM:'ImprovedConvLSTM','Deep-CNN':'Deep-CNN',RobustAirCompressor:'稳健空压机模型'};
  function context(){
    const active=control&&!['idle','failed'].includes(control.state);
    const model=active?control.settings?.model:$('controlModel').value;
    const dataset=active?control.settings?.dataset:$('controlDataset').value;
    return {active,model,dataset,name:modelNames[model]||model||'尚未选择',reference:model==='BearingPlayback',
      calibrated:active?Boolean(control.settings?.site_calibrated):Boolean($('controlCalibration').files[0])};
  }
  function configuration(){
    const info=context(),file=$('controlCalibration').files[0];
    text('runProfileLabel',info.active?'本次运行方案':'下次连接方案');
    text('runProfile',info.name+' · '+(info.dataset||'—'));
    text('modelConfigurationState',info.active?'本次正在使用此方案。请先停止并断开，再更换模型或校准文件。':
      '当前为待连接方案，点击「连接设备」时应用；修改期间不会启动录音。');
    text('modelScopeTitle',info.name);
    text('modelScopeBadge',info.reference?'指定样本验证':info.model==='Industrial'?'通用能力验证中':'原有模型 / 对照');
    text('modelScopeDescription',info.reference?
      '匹配项目指定的轴承测试音频，并用同步四麦定位该声音。适合当前样本联调；不能据此判断所有未知轴承故障。':
      info.model==='Industrial'?'先判断故障声音是否存在，再结合四麦空间证据定位与追踪。识别范围取决于已有训练数据和现场验证。':
      '使用当前数据集对应的原有分类模型，结合现有定位流程输出结果。不同模型与数据集的适用范围需要分别验证。');
    text('modelFlow',info.reference?'参考匹配 → 四麦定位 → 动态跟踪':'故障判定 → 空间定位 → 动态跟踪');
    const hop=current?.status?.detection?.update_seconds;
    text('modelCadence',info.active&&Number.isFinite(hop)?'每 '+hop+' 秒更新；耗时见实时监测':'按所选方案的窗口与步长运行');
    text('modelLampRule',info.reference?'目标匹配、当前方向可信且灯控启用':'现场校准通过、当前方向可信且灯控启用');
    text('modelResultMeaning',info.reference?'正常 = 未检出指定参考声音':'正常 = 当前模型范围内未检出故障');
    text('modelCalibrationState',info.active?(info.calibrated?'本次已加载现场校准。':'本次未加载现场校准。'):
      file?(info.reference?'轴承样本联调不接受此文件，请先移除。':'待连接时加载：'+file.name):
      info.reference?'轴承样本联调使用项目参考音，不需要现场校准文件。':'尚未选择；未满足现场校准条件时只显示模型提示。');
  }
  function overview(){
    const info=context(),detected=scene(),directions=detected.state==='fault'?(detected.directions||[]):[];
    const faults=detected.state==='fault'?(detected.faults?.length?detected.faults:directions.length?directions:[{label:detected.label}]):[];
    const state=['fault','normal','uncertain','unavailable','waiting'].includes(detected.state)?detected.state:'uncertain';
    $('overviewResult').dataset.state=state;
    text('overviewNetwork',control?.wifi?(info.active?stateLabels[control.state]:'配置已保存'):'尚未配置');
    text('overviewNetworkNote',control?.wifi?.host||'先配置网络，再连接设备');
    text('overviewModel',info.name);text('overviewModelNote',info.active?'本次运行方案':'点击检查范围与现场校准');
    text('overviewStorage',control?.storage?(control.storage.auto_delete_enabled?'自动清理开启':'自动清理关闭'):'配置不可用');
    text('overviewStorageNote',control?.storage?'完整四麦保存 · 总容量 '+control.storage.max_total_gb+' GB':'点击检查录音保存规则');
    const enabled=typeof control?.indicator_enabled==='boolean'?control.indicator_enabled:control?.indicator?.enable_fault_led;
    text('overviewIndicator',info.active?(enabled?'指示已启用':'本次指示关闭'):'未开始运行');
    const lampState=current?.status?.diagnosis?.board_led?.state;
    text('overviewIndicatorNote',lampState==='acknowledged'?'板端已确认灯位':lampState==='awaiting_ack'?'等待板端灯位回执':info.active?'有可信故障方位后指示':'连接后由可信故障结果驱动');
    const issues=[];
    if(controlError)issues.push(['控制服务暂不可用，检查本机监测服务。','device']);
    if(control?.error)issues.push([control.error,'device']);
    if(!control?.wifi)issues.push(['尚无有效 Wi-Fi 配置，请先完成设备配网。','settings','wifi']);
    if(control?.storage_error)issues.push(['录音保存配置需要检查：'+control.storage_error,'settings','storage']);
    if(control?.indicator_error)issues.push(['默认灯位配置需要检查：'+control.indicator_error,'settings','indicator']);
    if(info.reference)issues.push(['轴承样本联调仅验证指定声音，其他故障需切换合适的诊断方案。','models']);
    if(!info.reference&&!info.calibrated)issues.push(['本方案尚未加载现场校准，方向灯的现场确认条件未满足。','models']);
    if(info.reference&&$('controlCalibration').files[0])issues.push(['请移除现场校准文件，再连接轴承样本联调方案。','models']);
    const diagnosis=current?.status?.diagnosis;
    if(diagnosis?.worker_error)issues.push(['诊断处理异常：'+diagnosis.worker_error,'device']);
    if(diagnosis?.pending>1||diagnosis?.dropped_windows>0)issues.push(['存在处理积压或丢弃窗口，请检查实时处理状态。','live']);
    if(detected.state==='unavailable')issues.push(['当前检测结果不可用，不能将其视作正常。','device']);
    if(state==='fault')issues.unshift([directions.length?'已检出故障，进入实时监测查看方位与追踪。':'已检出故障，当前方位尚待确认。','live']);
    if(!issues.length)issues.push(['当前无配置错误提示，可按运行流程继续。','live']);
    const signature=JSON.stringify(issues),list=$('overviewIssues');
    if(list.dataset.signature!==signature){
      list.dataset.signature=signature;
      list.replaceChildren(...issues.map(([message,target,setup])=>{
        const item=make('li'),button=make('button','查看');button.type='button';
        button.onclick=()=>window.consoleNavigation.open(target,'',setup?{setup}:{});
        item.append(make('span',message),button);return item;
      }));
    }
    const stage=control?.state;
    const steps=[Boolean(control?.wifi&&control?.storage),['ready','recording','saving'].includes(stage),stage==='recording',stage==='saving'];
    ['Prepare','Connect','Detect','Review'].forEach((key,i)=>$('step'+key).dataset.state=steps[i]?'active':'waiting');
    text('stepPrepareNote',control?.wifi?'检查模型与保存规则':'先完成网络配置');
    text('stepConnectNote',stateLabels[stage]||'等待控制服务');
    text('stepDetectNote',stage==='recording'?'当前持续检测中':'等待开始检测');
    text('stepReviewNote',stage==='saving'?'正在保存本场录音':'停止后到记录与复核查看');
    const next=$('overviewNext');
    next.disabled=!control||busy||Boolean(control?.pending)||control?.configuring;
    let label='连接设备',hint='应用所选方案，连接板子后再开始检测。',action=()=> $('connectMonitor').click();
    if(controlError){label='检查服务状态';hint='控制服务不可用时，先检查服务。';action=()=>window.consoleNavigation.open('device');}
    else if(!control?.wifi){label='配置 Wi-Fi';hint='先完成网络配置，再返回这里连接。';action=()=>window.consoleNavigation.open('settings','',{setup:'wifi'});}
    else if(stage==='failed'){label='排查连接问题';hint='查看错误和板端信息，修复后重新连接。';action=()=>window.consoleNavigation.open('device');}
    else if(stage==='ready'){label='开始检测';hint='开始采集四麦声音，并持续识别与定位。';action=()=> $('recordMonitor').click();}
    else if(stage==='recording'&&detected.state==='unavailable'){label='检查采集与处理';hint='当前结果不可用，请先检查链路及输入。';action=()=>window.consoleNavigation.open('device');}
    else if(stage==='recording'){label=state==='fault'?'查看故障并追踪':'查看实时监测';hint='持续运行中；结束时使用上方「停止并保存」。';action=()=>window.consoleNavigation.open('live');}
    else if(stage==='connecting'||stage==='saving'){label=stage==='saving'?'正在保存…':'正在连接…';next.disabled=true;}
    else if(info.reference&&$('controlCalibration').files[0]){label='检查校准文件';hint='此联调方案使用内置参考音，请移除现场校准。';action=()=>window.consoleNavigation.open('models');}
    text('overviewNext',label);text('overviewNextHint',hint);next.onclick=action;
  }
  function device(){
    const connected=['ready','recording'].includes(control?.state);
    const allowed=connected&&!busy&&!control?.pending;
    const capabilities=control?.capabilities||[];
    $('probeDevice').disabled=!allowed||!capabilities.includes('probe');
    $('toggleIndicator').disabled=!allowed||!capabilities.includes('indicator-off');
    const enabled=typeof control?.indicator_enabled==='boolean'?control.indicator_enabled:control?.indicator?.enable_fault_led!==false;
    $('toggleIndicator').textContent=enabled?'关闭本次故障指示':'启用本次故障指示';
    text('indicatorRuntime',control?.pending==='indicator-off'?'正在关闭，等待板端确认熄灯。':connected?(enabled?'故障方向指示已启用，等待新的可信检测结果。':'本次故障方向指示已关闭，检测仍继续。'):'连接设备后可操作');
    const ping=control?.device;
    text('deviceConnection',stateLabels[control?.state]||'正在读取');
    text('deviceIp',ping?.ip||control?.wifi?.host||'—');
    text('deviceProtocol',Number.isFinite(ping?.proto)?String(ping.proto):'未取得板端回执');
    text('deviceSignal',Number.isFinite(ping?.rssi)?ping.rssi+' dBm':'—');
    text('deviceBuffers',Number.isFinite(ping?.buffers)?String(ping.buffers):'—');
    text('deviceSeen',ping?.received_at?clock(ping.received_at):'—');
    text('probeResult',control?.pending==='probe'?'正在读取板子状态…':control?.pending==='indicator-off'?'正在等待板子确认熄灯…':
      control?.error?'设备操作提示：'+control.error:connected?
      (ping?.ok?'已取得板端回执；最近读取 '+clock(ping.received_at):'设备已连接，可以读取状态。'):
      '先连接设备，再读取板端状态；不会另开录音连接。');
  }
  function metrics(){
    text('flowConnection',stateLabels[control?.state]||(current?'外部接收器采集中':'未连接'));
    configuration();overview();
    const preview=current?.status,detection=scene();
    const seconds=Number.isFinite(preview?.received_sample)?Math.max(0,(preview.received_sample-(preview.capture_start_sample||0))/48000):null;
    text('flowCapture',seconds===null?'—':seconds.toFixed(1)+' 秒');
    text('flowLatency',Number.isFinite(detection.seconds)?Math.round(detection.seconds*1000)+' ms':'—');
    const status=preview?.diagnosis;
    text('flowBacklog',Number.isFinite(status?.pending)?status.pending+' / '+(status.dropped_windows||0):'—');
    const badge=$('globalDetection'),state=detection.state;
    badge.dataset.state=state;
    text('globalDetection',state==='fault'?'当前有故障声':state==='normal'?'当前正常':
      state==='uncertain'?'当前无法判定':state==='unavailable'?'检测数据不可用':
      control?.state==='recording'?'等待检测结果':'未开始检测');
    const channels=preview?.files?.['raw_preview.wav']?.channel_quality||[];
    for(let i=0;i<4;i++){
      const row=channels[i],v=microphones[i];
      v.card.dataset.state=row?(row.flat||row.clipping_fraction>.01?'attention':'ready'):'waiting';
      v.level.textContent=row?row.rms_dbfs.toFixed(1)+' dBFS':'等待实时采集';
      v.fill.style.width=row?Math.max(0,Math.min(100,(row.rms_dbfs+80)/80*100))+'%':'0';
      v.note.textContent=row?(row.flat?'波形无变化，请结合现场检查':'通道有变化')+' · 削波 '+(row.clipping_fraction*100).toFixed(2)+'%':'暂无当前通道证据';
    }
  }
  function tracking(){
    const detected=scene(),directions=detected.state==='fault'?(detected.directions||[]):[];
    const faults=detected.state==='fault'?(detected.faults?.length?detected.faults:directions.length?directions:[{label:detected.label,angle:null}]):[];
    text('trackingCount',directions.length?directions.length+' 条当前可信方位':'暂无当前可信方位');
    text('trackingMessage',detected.state==='fault'?'故障存在与方位确认分别处理，下面列出每路当前结果。':
      detected.state==='normal'?'当前未检出故障声，不发送故障方向。':
      detected.state==='unavailable'?'当前数据已中断或过期，未沿用旧方位。':'开始检测后，按每路故障声音持续更新方向。');
    const signature=JSON.stringify(faults);
    if(signature!==rowSignature){
      rowSignature=signature;
      $('activeFaultTracks').replaceChildren(...faults.map(row=>{
        const valid=Number.isFinite(row.angle),card=make('div',undefined,'operator-track');
        card.dataset.state=valid?'located':'pending';
        const identity=make('span',Number.isInteger(row.track_id)?'声源轨迹 #'+row.track_id:'待定位故障','track-identity');
        const title=make('strong',window.workbench.faultType(row.label));
        const angle=make('span',valid?window.workbench.direction(row.angle):'方位确认中','track-direction');
        const velocity=make('small',valid&&Number.isFinite(row.angular_velocity_deg_s)?row.angular_velocity_deg_s.toFixed(1)+' °/秒':'暂无当前角速度');
        card.append(identity,title,angle,velocity);return card;
      }));
    }
    const id=current?.id||'';
    if(id!==session){session=id;traces.clear();$('trackingSource').dataset.signature='';}
    if(Number.isFinite(detected.end_sample)){
      const end=(detected.end_sample-(current?.status?.capture_start_sample||0))/48000;
      for(const row of directions){
        const key=String(row.track_id??row.angle);
        let trace=traces.get(key);
        if(!trace){trace={label:window.workbench.faultType(row.label),points:[]};traces.set(key,trace);}
        if(!trace.points.length||trace.points.at(-1).sample!==detected.end_sample){
          trace.points.push({sample:detected.end_sample,t:end,angle:row.angle});
          trace.points=trace.points.filter(p=>end-p.t<=20).slice(-120);
        }
      }
      for(const [key,trace] of traces)if(trace.points.length&&end-trace.points.at(-1).t>20)traces.delete(key);
    }
    const ids=[...traces.keys()],select=$('trackingSource'),keys=ids.join('|');
    if(select.dataset.signature!==keys){
      const old=select.value;select.replaceChildren(...(ids.length?ids.map(key=>new Option('#'+key+' · '+traces.get(key).label,key)):[new Option('暂无轨迹','')]));
      if(ids.includes(old))select.value=old;select.dataset.signature=keys;
    }
    plot();
  }
  function plot(){
    if(mode!=='live'||!$('trackingTrace').open)return;
    const canvas=$('trackingPlot'),width=canvas.clientWidth||600,height=canvas.clientHeight||190,ratio=devicePixelRatio||1;
    canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);
    const c=canvas.getContext('2d');c.scale(ratio,ratio);c.clearRect(0,0,width,height);
    const series=traces.get($('trackingSource').value)?.points||[];
    c.font=canvasFont(11);c.fillStyle='#586e80';
    if(!series.length){c.fillText('等待实际方位记录',20,30);return;}
    const expected=current?.status?.detection?.update_seconds||(current?.status?.detection?.scope==='bearing_reference'?.2:.5);
    const end=series.at(-1).t,start=Math.max(0,end-20),span=Math.max(1,end-start),left=42,right=width-15,top=12,bottom=height-26;
    for(let angle=0;angle<=360;angle+=90){
      const y=bottom-(bottom-top)*angle/360;c.strokeStyle='#c8d8e4';c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();
      c.textAlign='right';c.fillText(angle+'°',left-6,y+4);
    }
    c.textAlign='left';c.fillText(start.toFixed(1)+'s',left,height-7);c.textAlign='right';c.fillText(end.toFixed(1)+'s',right,height-7);
    c.strokeStyle='#bc2946';c.lineWidth=2;c.beginPath();let previous=null;
    for(const point of series){
      if(point.t<start)continue;
      const x=left+(point.t-start)/span*(right-left),y=bottom-point.angle/360*(bottom-top);
      if(!previous||point.t-previous.t>expected*1.5+.01||Math.abs(point.angle-previous.angle)>180)c.moveTo(x,y);else c.lineTo(x,y);
      previous=point;
    }
    c.stroke();
  }
  async function health(){
    if(healthBusy)return;healthBusy=true;$('refreshHealth').disabled=true;text('healthSummary','正在检查本机配置与空间…');
    try{
      const response=await fetch('/api/system',{cache:'no-store'});const result=await response.json();
      if(!response.ok)throw Error(result.error||'当前服务未提供系统检查，请刷新操作台');
      healthAt=Date.now();
      text('healthSummary',(result.state==='ready'?'本机配置检查通过':'部分配置需要检查')+' · '+clock(result.checked_at));
      $('healthChecks').replaceChildren(...(result.checks||[]).map(row=>{
        const item=make('div',undefined,'health-item');item.dataset.state=row.state;
        item.append(make('strong',row.label),make('span',row.state==='ready'?'可用':row.detail||'需检查'));return item;
      }));
      text('healthDisk',Number.isFinite(result.disk?.free_bytes)?(result.disk.free_bytes/1e9).toFixed(1)+' GB':'—');
      text('healthRecordings',result.session_count??'—');text('healthProject',result.project||'—');
      text('healthDependencies',(result.dependencies||[]).map(row=>row.name+' '+(row.version||'未安装')).join(' · '));
    }catch(error){text('healthSummary','检查未完成：'+error.message);}
    finally{healthBusy=false;$('refreshHealth').disabled=false;}
  }
  $('refreshHealth').onclick=health;$('trackingSource').onchange=plot;$('trackingTrace').ontoggle=plot;
  window.addEventListener('resize',plot);
  return {
    control(next,error='',isBusy=false){control=next;controlError=error;busy=isBusy;device();metrics();},
    sync(live,nextMode){mode=nextMode;current=live.groups?.find(g=>g.id===live.current_id&&g.status?.live)||null;window.workbench.live(current,mode);metrics();tracking();},
    view(next){mode=next;configuration();overview();if(next==='device'&&Date.now()-healthAt>30000)health();if(next==='settings')$('deviceSettings').open=true;plot();},
    unavailable(){controlError='service unavailable';metrics();tracking();}
  };
})();
