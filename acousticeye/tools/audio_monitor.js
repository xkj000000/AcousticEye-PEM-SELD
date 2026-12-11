'use strict';
const $=id=>document.getElementById(id);
const views=[],groupMap=new Map(),roles=['raw','source_1','source_2','source_3'];
const requestedView=new URLSearchParams(location.search);
let archiveDefaults=null;
let mode='overview',selected='',currentLive='',running=false,queued=false,forceNext=false;
let epoch=0,timer=null,catalogAt=0;
const setText=(el,text)=>{if(el.textContent!==text)el.textContent=text;};
const seconds=value=>Number.isFinite(value)?value.toFixed(1):'—';
/* 画布文字的字体栈从 CSS 变量 --sans 读取，保证与页面其余文字完全一致。
   取不到时（样式未加载）回退到同一套硬编码栈，不改变任何绘制逻辑。 */
const canvasFont=px=>{
  const v=getComputedStyle(document.documentElement).getPropertyValue('--sans').trim();
  return px+'px '+(v||'system-ui,-apple-system,"Segoe UI","Microsoft YaHei","PingFang SC",sans-serif');
};

function createView(i){
  const panel=document.createElement('section');panel.className='panel';
  const title=i?'分离音轨 '+i:'原始四麦';
  panel.innerHTML=`<div class="panel-top">
    <div class="panel-title"><h3>${title}</h3><span class="pill source-state"></span></div>
    <div class="source-detail">${i?'等待方向':'包含现场的混合声音'}</div>
  </div><div class="panel-body">
    <div class="empty-message"><span class="empty-icon" aria-hidden="true">${i?'↗':'∿'}</span><span>${i?'暂无可试听的分离声音':'暂无可试听的原始录音'}</span></div>
    <div class="track-ready">
      <audio controls preload="none" aria-label="试听${title}"></audio>
      <div class="track-caption"><span class="audio-note"></span><a class="full-file" hidden>下载 WAV</a></div>
    </div>
    <div class="file-controls" hidden><label>试听文件<select class="file" aria-label="选择${title}文件"></select></label><label class="channel-label" hidden>麦克风<select class="channel" aria-label="选择${title}通道"><option value="0">1</option></select></label></div>
    <div class="track-ready">
      <details class="plots" open><summary>波形与声谱</summary>
        <div class="metrics"><span class="level">—</span><small>RMS dBFS</small><span class="peak">峰值 —</span></div>
        <div class="meter"><span></span></div><div class="meta"></div>
        <div class="plot-label">波形<span>幅度 / FS</span></div><canvas class="plot wave" role="img" aria-label="${title}波形"></canvas>
        <div class="plot-label">平均幅度谱<span>dBFS</span></div><canvas class="plot spectrum" role="img" aria-label="${title}平均幅度谱"></canvas>
        <div class="plot-label">时频图<span>频率 / Hz</span></div><canvas class="plot heat" role="img" aria-label="${title}时频图"></canvas>
        <div class="tooltip">移入声谱查看时间、频率与电平</div>
        <details class="file-path"><summary>文件位置</summary><div class="path"></div></details>
      </details>
    </div><div class="panel-error" role="status"></div>
  </div>`;
  $('panels').append(panel);
  const v={panel,index:i,file:panel.querySelector('.file'),channel:panel.querySelector('.channel'),audio:panel.querySelector('audio'),fullFile:panel.querySelector('.full-file'),data:null,key:'',fileSignature:null,controller:null};
  v.file.onchange=()=>{
    v.channel.value='0';v.manual=true;
    if(mode==='archive'){
      showArchiveRange(savedRange(groupMap.get(selected)?.files?.find(file=>file.id===v.file.value)));
    }
    kick(true);
  };
  v.channel.onchange=()=>kick(true);
  v.audio.onplay=()=>{window.workbench.pauseAudio();views.forEach(x=>{if(x!==v)x.audio.pause();});setText(panel.querySelector('.audio-note'),'正在试听 · 此面板保留画面，状态继续更新');};
  v.audio.onpause=v.audio.onended=()=>{kick();};
  v.audio.onerror=()=>{if(v.audio.getAttribute('src'))setText(panel.querySelector('.panel-error'),'这段试听暂不可用，请刷新后重试。');};
  panel.querySelector('.plots').ontoggle=()=>draw(v);
  panel.querySelector('.heat').addEventListener('mousemove',e=>heatTooltip(v,e));views.push(v);
}
roles.forEach((_,i)=>createView(i));

async function api(url,signal){
  const response=await fetch(url,{signal:signal||AbortSignal.timeout(8000),cache:'no-store'});
  const data=await response.json();if(!response.ok)throw Error(data.error||'本地服务暂不可用');return data;
}
function resetViews(){
  for(const v of views){v.controller?.abort();v.audio.pause();v.audio.removeAttribute('src');v.data=null;v.key='';v.manual=false;v.fileSignature=null;v.panel.classList.remove('has-data');}
}
function choose(id){if(id!==selected){selected=id;archiveDefaults=null;resetViews();}}

function savedRange(file){
  const m=file?.metadata;
  if(!file?.saved_event||!Number.isFinite(m?.start_sample)||!Number.isFinite(m?.end_sample))return null;
  const rate=m.sample_rate||48000;
  return {file,start:m.start_sample/rate,end:m.end_sample/rate};
}
function archiveAudition(files){
  if(files.some(f=>f.full_track))return null;
  const events=files.map(savedRange).filter(Boolean);
  if(!events.length)return null;
  let pair=null;
  for(let i=0;i<events.length;i++){
    const a=events[i];
    for(const b of events.slice(i+1)){
      if(a.file.metadata.source_id===b.file.metadata.source_id)continue;
      const start=Math.max(a.start,b.start),end=Math.min(a.end,b.end);
      const clean=Number(!a.file.metadata.missing_samples&&!b.file.metadata.missing_samples);
      if(end-start<.05)continue;
      if(!pair||clean>pair.clean||clean===pair.clean&&end-start>pair.end-pair.start){
        pair={start,end,clean,files:[a.file,b.file]};
      }
    }
  }
  if(pair)return pair;
  const first=events[0];
  return {start:first.start,end:first.end,files:[first.file]};
}
function showArchiveRange(range){
  if(!range||range.end-range.start<.05)return;
  $('start').value=String(Math.ceil(range.start*1000)/1000);
  const span=String(Math.min(10,Math.floor((range.end-Number($('start').value))*1000)/1000));
  const control=$('span');
  control.querySelector('option[data-clip]')?.remove();
  if(!Array.from(control.options).some(o=>o.value===span)){
    const option=new Option(span,span);
    option.dataset.clip='true';
    control.add(option);
  }
  control.value=span;
}

function recordingLabel(group){
  const stamp=group.name.match(/^(离线回放 · )?(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_\d+$/);
  if(!stamp)return group.name;
  const [,prefix,year,month,day,hour,minute,second]=stamp;
  return (prefix||'')+year+'-'+month+'-'+day+' '+hour+':'+minute+':'+second;
}

function renderHistory(){
  const library=$('recordingLibrary');
  library.hidden=mode!=='archive';
  if(library.hidden)return;
  const groups=[...groupMap.values()].filter(g=>['session','replay'].includes(g.kind)&&g.files?.length)
    .sort((a,b)=>b.id.localeCompare(a.id));
  const stamp=date=>String(date.getFullYear())+String(date.getMonth()+1).padStart(2,'0')+String(date.getDate()).padStart(2,'0');
  const today=new Date(),yesterday=new Date(today);yesterday.setDate(yesterday.getDate()-1);
  const count=date=>groups.filter(g=>g.id.includes('/'+stamp(date)+'_')).length;
  setText($('historySummary'),'今天 '+count(today)+' 场 · 昨天 '+count(yesterday)+' 场 · 共 '+groups.length+' 场可回看');
  setText($('historyAvailability'),count(today)?'选择一场录音，查看诊断记录或回听声音。':
    '今天暂无保留的可回放录音。列表只显示仍保存在本项目中的音频。');
  const signature=selected+'|'+groups.map(g=>g.id+':'+g.files.length).join('|');
  if(library.dataset.signature===signature)return;
  library.dataset.signature=signature;
  $('historyRecordings').replaceChildren(...groups.map(group=>{
    const row=document.createElement('div');row.className='history-recording';
    row.classList.toggle('selected',group.id===selected);
    const text=document.createElement('div'),title=document.createElement('strong'),detail=document.createElement('span');
    title.textContent=recordingLabel(group);
    const s=group.status;
    const duration=Number.isFinite(s?.received_sample)?Math.max(0,(s.received_sample-(s.capture_start_sample||0))/48000):null;
    detail.textContent=(duration!==null?'采集 '+duration.toFixed(1)+' 秒 · ':'')+'录音与检测记录';
    text.append(title,detail);
    const actions=document.createElement('div');actions.className='history-actions';
    for(const [label,target] of [['查看检测','diagnostics'],['打开录音','audioReview']]){
      const button=document.createElement('button');button.type='button';button.textContent=label;
      button.setAttribute('aria-label',label+' · '+recordingLabel(group));
      button.onclick=()=>{
        choose(group.id);$(target).open=true;
        kick(true).then(()=>$(target).scrollIntoView({block:'start'}));
      };
      actions.append(button);
    }
    row.append(text,actions);return row;
  }));
}

function renderGroups(){
  if(mode==='archive'&&selected){const url=new URL(location.href);url.searchParams.set('session',selected);history.replaceState(null,'',url.pathname+url.search);}
  const list=[...groupMap.values()].filter(g=>mode==='archive'||g.kind==='session');
  const signature=mode+'|'+list.map(g=>g.id+g.name).join('|');
  if($('group').dataset.signature!==signature){
    $('group').replaceChildren(new Option(mode==='live'?'等待新录音':'选择一场录音',''),...list.map(g=>new Option(recordingLabel(g),g.id)));$('group').dataset.signature=signature;
  }
  $('group').value=selected;
  const group=groupMap.get(selected),files=mode==='live'?(group?.files||[]).filter(f=>f.id.includes('/.monitor/')):(group?.files||[]);
  if(mode==='archive'&&files.length&&archiveDefaults===null){
    archiveDefaults=archiveAudition(files)||false;
    if(archiveDefaults)showArchiveRange(archiveDefaults);
  }
  const savedTracks=mode==='archive'&&files.some(f=>f.full_track);
  const single=group?.status?.max_sources===1;
  $('panels').classList.toggle('single-source',single);
  $('panels').classList.toggle('show-separated',$('showSeparated').checked);
  for(const v of views){
    v.panel.hidden=v.index>0&&(!$('showSeparated').checked||(single&&v.index>1));
    const choices=files.filter(f=>v.index?f.role!=='raw':f.role==='raw');
    const old=v.file.value,signature=choices.map(f=>f.id+f.label+f.role).join('|');
    if(signature!==v.fileSignature){
      const optionLabel=f=>f.id.includes('/.monitor/')?'最近 2 秒 · '+(f.role==='raw'?'原始四麦':
        f.metadata?.source_id?'声源 '+f.metadata.source_id:'分离声音'):f.label;
      v.file.replaceChildren(new Option(v.index?'选择分离音轨':'选择原始声音',''),...choices.map(f=>new Option(optionLabel(f),f.id)));v.fileSignature=signature;
      const desired=mode==='archive'&&archiveDefaults&&v.index
        ? archiveDefaults.files[v.index-1]
        : files.find(f=>f.role===roles[v.index]&&(!savedTracks||!v.index||f.full_track));
      v.file.value=v.manual&&choices.some(f=>f.id===old)?old:desired?.id||'';
    }
    v.entry=files.find(f=>f.id===v.file.value);
    v.panel.querySelector('.file-controls').hidden=!choices.length||mode==='live'&&!v.entry;
    updateSource(v,group);
  }
}

function previewHeading(view,metadata){
  if(!metadata.direction_valid||!Number.isFinite(metadata.direction_deg))return '方向未确认';
  const direction=metadata.direction_deg;
  if(mode!=='live'||!view.audio.paused)return window.workbench.direction(direction);
  const key=view.entry.id;
  const sample=metadata.end_sample??metadata.updated_at;
  const distance=(a,b)=>Math.abs((a-b+540)%360-180);
  let hold=view.heading;
  if(!hold||hold.key!==key){
    hold=view.heading={key,sample,angle:null,candidate:direction,hits:1};
  }else if(sample!==hold.sample){
    hold.sample=sample;
    if(hold.angle!==null&&distance(hold.angle,direction)<=6){
      hold.candidate=hold.angle;
      hold.hits=0;
    }else{
      if(distance(hold.candidate,direction)>8){
        hold.candidate=direction;
        hold.hits=0;
      }
      if(++hold.hits>=3)hold.angle=hold.candidate;
    }
  }
  return hold.angle===null?'方向确认中':window.workbench.direction(hold.angle);
}

function updateSource(v,group){
  const metadata=(v.entry&&(!v.audio.paused?v.loadedMetadata:v.entry.metadata))||{},state=group?.status;
  const pill=v.panel.querySelector('.source-state'),detail=v.panel.querySelector('.source-detail');let text=v.index?'暂无声音':'等待声音',tone='';
  if(v.entry){
    if(mode==='archive')text=v.entry.full_track?'整场可听':v.entry.id.includes('/.monitor/')?'预览':'已保存';
    else if(state?.state==='closed')text='本场已结束';
    else if(!state?.live){text='更新已中断';tone='wait';}
    else if(metadata.updated_at&&Date.now()/1000-metadata.updated_at>3){text='等待新片段';tone='wait';}
    else if(v.index===0){text='原始采集';tone='good';}
    else if(metadata.active===false)text='该段无活动';
    else{text='增强片段';tone='good';}
  }else if(v.index&&state?.live&&!state.realtime_beam){text='正在学习';tone='wait';}
  setText(pill,text);pill.className='pill source-state '+tone;
  pill.hidden=!v.entry&&tone!=='wait';
  let info='包含现场的混合声音';
  if(v.index){
    info=metadata.direction_valid&&Number.isFinite(metadata.direction_deg)?previewHeading(v,metadata):
      v.entry?.full_track?'整场分离声音':v.entry?'方向未确认':'等待方向';
    if(metadata.source_id)info+=' · 声源 '+metadata.source_id;
  }
  setText(detail,info);
}
function renderSummary(){
  const group=groupMap.get(selected),s=group?.status;
  const start=s?.capture_start_sample||0;
  let capture=Number.isFinite(s?.received_sample)?Math.max(0,(s.received_sample-start)/48000):null;
  const processed=Number.isFinite(s?.processed_sample)?Math.max(0,(s.processed_sample-start)/48000):null;
  const lag=capture!==null&&processed!==null?Math.max(0,capture-processed):null;
  let title='等待采集',hint='连接设备后点击「开始检测」。',badge='等待开始',tone='';
  let timeLabel='已录时长';
  if(mode==='archive'){
    title=group?'正在回看录音':'请选择一场录音';badge='记录与复核';
    hint=group?'要对比同一段声音，选择「同一时间片段」，再设置起始时间。':'用下方的录音列表选择要回听的场次。';
    if(capture===null&&views[0].data){
      capture=views[0].data.duration_s;
      timeLabel='原始文件时长';
    }else timeLabel='本场录音时长';
  }else if(s?.state==='closed'){
    title='本场录音已结束';badge='已结束';
    hint=s.error?'声音处理遇到错误，可回看已保留的音频。':
      s.phase==='insufficient_data'?'本场较短，可回听保存下来的原始录音。':'回听本场录音可查看保存下来的音频和检测结果。';
  }else if(s&&!s.live){
    title='录音数据暂未更新';badge='更新中断';tone='wait';
    hint='下方保留了最后一次收到的声音，请检查上方的监测连接。';
  }else if(s?.live){
    title='持续检测中';badge='采集中';tone='good';
    const hasTracks=views.some(view=>view.index>0&&view.entry);
    hint=hasTracks?'可以在下方试听各路声音。录完请点击「停止并保存」。':'原始四麦声音正在采集，当前判断见上方检测总览。';
    if(s.error||s.phase==='failed'&&!s.realtime_beam){
      badge='声音处理异常';tone='bad';hint=s.error||'请查看上方的监测状态。';
    }
    const raw=s.files?.['raw_preview.wav'];
    if(raw?.updated_at&&Date.now()/1000-raw.updated_at>3)hint+=' 原始声音暂未更新。';
  }
  setText($('phaseTitle'),title);setText($('phaseHint'),hint);setText($('phaseBadge'),badge);$('phaseBadge').className='pill '+tone;
  setText($('captured').previousElementSibling,timeLabel);
  $('openSavedRecording').hidden=mode!=='live'||s?.state!=='closed';
  $('recordingTime').hidden=capture===null;
  $('captureDetails').hidden=mode!=='live'||processed===null;
  for(const [id,value] of [['captured',capture],['processed',processed],['backlog',lag]]){
    const text=seconds(value);if($(id).dataset.value!==text){$(id).replaceChildren(document.createTextNode(text),Object.assign(document.createElement('small'),{textContent:'秒'}));$(id).dataset.value=text;}
  }
}

function canvasArea(canvas){
  const ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=Math.max(1,Math.round(w*ratio));canvas.height=Math.max(1,Math.round(h*ratio));
  const c=canvas.getContext('2d');c.scale(ratio,ratio);c.fillStyle='rgba(255,255,255,0.5)';c.fillRect(0,0,w,h);c.font=canvasFont(10);return {c,w,h,left:43,right:w-9,top:7,bottom:h-23};
}
function axes(a,xmin,xmax,ymin,ymax,unit='s'){
  const {c,left,right,top,bottom}=a;c.lineWidth=1;c.strokeStyle='#d7e0ec';c.fillStyle='#8496ab';
  for(let j=0;j<3;j++){const y=bottom-(bottom-top)*j/2;c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();c.textAlign='right';c.fillText((ymin+(ymax-ymin)*j/2).toFixed(ymax-ymin<=2?2:0),left-6,y+3);}
  for(let j=0;j<4;j++){const x=left+(right-left)*j/3;c.textAlign=j===3?'right':j===0?'left':'center';c.fillText((xmin+(xmax-xmin)*j/3).toFixed(xmax>100?0:1)+(j===3?' '+unit:''),x,bottom+15);}
}
function drawWave(v){
  const d=v.data,a=canvasArea(v.panel.querySelector('.wave')),lim=Number($('amplitude').value);axes(a,d.start_s,d.end_s,-lim,lim);
  const {c,left,right,top,bottom}=a;c.save();c.beginPath();c.rect(left,top,right-left,bottom-top);c.clip();c.strokeStyle=v.accent;c.beginPath();
  for(let i=0;i<d.waveform.min.length;i++){const x=left+(right-left)*i/Math.max(1,d.waveform.min.length-1);c.moveTo(x,bottom-(d.waveform.min[i]+lim)/(2*lim)*(bottom-top));c.lineTo(x,bottom-(d.waveform.max[i]+lim)/(2*lim)*(bottom-top));}c.stroke();c.restore();
}
function drawSpectrum(v){
  const d=v.data,a=canvasArea(v.panel.querySelector('.spectrum')),max=Number($('maxHz').value);axes(a,0,max,-100,0,'Hz');const {c,left,right,top,bottom}=a;c.strokeStyle=v.accent;c.beginPath();
  d.spectrum.hz.forEach((f,i)=>{const x=left+(right-left)*f/max,y=bottom-(Math.max(-100,Math.min(0,d.spectrum.dbfs[i]))+100)/100*(bottom-top);i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();
}
const colorLut=new Uint8ClampedArray(256*4),anchors=[[255,255,255],[211,241,234],[143,214,203],[88,167,226],[59,74,140]];
for(let i=0;i<256;i++){const p=i/255*4,a=Math.min(3,Math.floor(p)),f=p-a;for(let c=0;c<3;c++)colorLut[i*4+c]=Math.round(anchors[a][c]+(anchors[a+1][c]-anchors[a][c])*f);colorLut[i*4+3]=255;}
function prepareHeat(v){
  const s=v.data.spectrogram;v.bytes=Uint8Array.from(atob(s.data),c=>c.charCodeAt(0));const image=document.createElement('canvas');image.width=s.width;image.height=s.height;
  const ctx=image.getContext('2d'),pixels=ctx.createImageData(s.width,s.height);
  for(let t=0;t<s.width;t++)for(let f=0;f<s.height;f++){const value=v.bytes[t*s.height+f]*4,index=((s.height-1-f)*s.width+t)*4;pixels.data[index]=colorLut[value];pixels.data[index+1]=colorLut[value+1];pixels.data[index+2]=colorLut[value+2];pixels.data[index+3]=255;}
  ctx.putImageData(pixels,0,0);v.heatImage=image;
}
function drawHeat(v){
  const d=v.data,a=canvasArea(v.panel.querySelector('.heat'));v.heatArea=a;axes(a,d.start_s,d.end_s,0,Number($('maxHz').value));a.c.imageSmoothingEnabled=false;a.c.drawImage(v.heatImage,a.left,a.top,a.right-a.left,a.bottom-a.top);
}
function heatTooltip(v,event){
  if(!v.data||!v.heatArea)return;const rect=event.target.getBoundingClientRect(),a=v.heatArea,x=event.clientX-rect.left,y=event.clientY-rect.top;if(x<a.left||x>a.right||y<a.top||y>a.bottom)return;
  const s=v.data.spectrogram,t=Math.min(s.width-1,Math.floor((x-a.left)/(a.right-a.left)*s.width)),f=Math.min(s.height-1,Math.floor((a.bottom-y)/(a.bottom-a.top)*s.height));
  setText(v.panel.querySelector('.tooltip'),'窗中心 '+(v.data.start_s+s.first_frame_center_s+t*s.frame_step_s).toFixed(3)+' s · '+(f*s.bin_step_hz).toFixed(0)+' Hz · '+(v.bytes[t*s.height+f]/255*100-100).toFixed(1)+' dBFS');
}
function draw(v){if(v.data&&v.panel.querySelector('.plots').open){v.accent=getComputedStyle(v.panel).getPropertyValue('--accent');drawWave(v);drawSpectrum(v);drawHeat(v);}}

async function loadView(v,force,runEpoch){
  if(!$('audioReview').open||v.panel.hidden)return;
  if(!v.entry){
    v.controller?.abort();
    if(v.audio.hasAttribute('src')){
      v.audio.pause();v.audio.removeAttribute('src');v.audio.load();
    }
    v.fullFile.hidden=true;v.fullFile.removeAttribute('href');
    v.data=null;v.key='';v.loadedMetadata=null;v.panel.classList.remove('has-data');
    setText(v.panel.querySelector('.level'),'—');
    setText(v.panel.querySelector('.peak'),'峰值 —');
    setText(v.panel.querySelector('.meta'),v.index?'暂无分离声音':'等待可用音频');
    setText(v.panel.querySelector('.panel-error'),'');
    v.panel.querySelector('.meter span').style.width='0';
    return;
  }
  if(!v.audio.paused&&!v.audio.ended)return;
  v.audio.preload=mode==='archive'?'metadata':'none';
  const full=mode==='archive'&&v.entry.full_track&&$('listenRange').value==='full';
  const fullUrl=full?'/api/full-audio?id='+encodeURIComponent(v.entry.id):'';
  const saved=mode==='archive'&&!v.entry.id.includes('/.monitor/');
  v.fullFile.hidden=!saved;
  if(saved){
    v.fullFile.href='/api/full-audio?id='+encodeURIComponent(v.entry.id);
    v.fullFile.download=v.entry.id.split('/').pop();
  }
  const params=new URLSearchParams({id:v.file.value,channel:v.channel.value,start:mode==='live'?'0':$('start').value,span:mode==='live'?'2':$('span').value,fft:$('fft').value,max_hz:$('maxHz').value,latest:mode==='live'?'1':'0'});
  const key=params.toString()+'|'+(v.entry?.version||'');if(!force&&key===v.key&&v.data)return;
  v.controller?.abort();v.controller=new AbortController();const timeout=setTimeout(()=>v.controller?.abort(),8000);
  try{
    const d=await api('/api/analysis?'+params,v.controller.signal);if(runEpoch!==epoch)return;
    v.data=d;v.key=key;v.loadedMetadata=v.entry?.metadata;v.panel.classList.add('has-data');
    const old=v.channel.value,channelSignature=String(d.channels);
    if(v.channel.dataset.count!==channelSignature){v.channel.replaceChildren(...Array.from({length:d.channels},(_,i)=>new Option(d.channels===4?['右 / 1','左 / 2','前 / 3','后 / 4'][i]:String(i+1),String(i))));v.channel.dataset.count=channelSignature;v.channel.value=Number(old)<d.channels?old:'0';}
    v.panel.querySelector('.channel-label').hidden=d.channels<=1;
    setText(v.panel.querySelector('.audio-note'),full?'播放整场音轨':'试听 '+seconds(d.start_s)+'–'+seconds(d.end_s)+' 秒');
    setText(v.panel.querySelector('.level'),d.rms_dbfs.toFixed(1));setText(v.panel.querySelector('.peak'),'峰值 '+d.peak_dbfs.toFixed(1));v.panel.querySelector('.meter span').style.width=Math.max(0,Math.min(100,(d.rms_dbfs+80)/80*100))+'%';
    setText(v.panel.querySelector('.meta'),d.start_s.toFixed(3)+'–'+d.end_s.toFixed(3)+' s · '+d.sample_rate/1000+' kHz · 削波 '+(d.clipping_fraction*100).toFixed(3)+'%');
    setText(v.panel.querySelector('.path'),d.id);setText(v.panel.querySelector('.panel-error'),'');prepareHeat(v);draw(v);
    const audioUrl=fullUrl||'/api/audio?snapshot='+encodeURIComponent(d.snapshot);if(v.audio.getAttribute('src')!==audioUrl)v.audio.src=audioUrl;
  }catch(error){if(error.name!=='AbortError'&&runEpoch===epoch)setText(v.panel.querySelector('.panel-error'),error.message+(v.data?' · 保留上次画面':''));}
  finally{clearTimeout(timeout);}
}
async function refresh(force){
  const runEpoch=epoch,live=await api('/api/live');currentLive=live.current_id||'';
  window.operatorConsole.sync(live,mode);
  if(!['live','archive'].includes(mode)){
    $('service').className='service';setText($('service'),'本机服务已连接');return;
  }
  for(const group of live.groups){const old=groupMap.get(group.id);groupMap.set(group.id,{...old,...group,files:mode==='archive'&&old?.files?.length?old.files:group.files});}
  if(mode==='archive'&&(!catalogAt||force||Date.now()-catalogAt>5000)){
    const inventory=await api('/api/catalog');catalogAt=Date.now();
    for(const group of inventory.groups){const state=live.groups.find(g=>g.id===group.id);groupMap.set(group.id,state?{...group,status:state.status,files:mode==='live'?state.files:group.files}:group);}
  }
  if(runEpoch!==epoch)return;
  if(mode==='live'&&$('follow').checked) {
    if(currentLive)choose(currentLive);
    else if(!selected&&live.groups.length)choose(live.groups[0].id);
  }
  if(mode==='archive'&&!selected){
    const requested=groupMap.get(requestedView.get('session'));
    const latest=[...groupMap.values()].filter(g=>(g.kind==='session'||g.kind==='replay')&&g.files?.some(f=>f.saved_event||f.full_track))
      .sort((a,b)=>b.id.localeCompare(a.id))[0];
    choose(requested?.id||latest?.id||[...groupMap.keys()][0]||'');
  }
  renderGroups();renderHistory();renderSummary();window.workbench.sync(groupMap.get(selected),mode,force);
  await Promise.all(views.map(v=>loadView(v,force,runEpoch)));if(runEpoch!==epoch)return;renderSummary();
  $('service').className='service';setText($('service'),'本机服务已连接');
  const s=groupMap.get(selected)?.status;
  $('notice').hidden=!(mode==='live'&&s&&!s.live&&s.state!=='closed');
  setText($('notice'),'实时声音暂未更新。下面显示最后一次收到的音频。');
}
function schedule(){clearTimeout(timer);const rate=Number($('rate').value);if(rate>0)timer=setTimeout(()=>{if(!document.hidden)kick();else schedule();},document.hidden?3000:rate);}
async function kick(force=false){
  clearTimeout(timer);if(force){epoch++;views.forEach(v=>v.controller?.abort());}forceNext=forceNext||force;
  if(running){queued=true;return;}running=true;const requestForce=forceNext;forceNext=false;
  try{await refresh(requestForce);}catch(error){if(error.name!=='AbortError'){window.workbench.serviceUnavailable();window.operatorConsole.unavailable();$('service').className='service error';setText($('service'),'监测服务暂不可用');$('notice').hidden=false;setText($('notice'),error.message+'。请重新打开工作台。');}}
  finally{running=false;if(queued){queued=false;queueMicrotask(()=>kick());}else schedule();}
}
function setMode(next,sessionId='',options={}){
  const previous=mode;
  mode=next;choose('');choose(sessionId);catalogAt=0;document.body.dataset.mode=mode;
  for(const key of ['overview','live','device','archive','models','settings'])$(key+'Mode').setAttribute('aria-pressed',String(mode===key||key==='archive'&&mode==='replay'));
  $('overviewView').hidden=mode!=='overview';$('modelsView').hidden=mode!=='models';
  $('monitorView').hidden=!['live','archive'].includes(mode);$('replayView').hidden=mode!=='replay';
  $('deviceView').hidden=mode!=='device';$('settingsView').hidden=mode!=='settings';
  $('controlPanel').hidden=false;
  (mode==='overview'?$('overviewDetectionSlot'):$('liveDetectionSlot')).append($('detectionHero'));
  $('recordingLibrary').hidden=mode!=='archive';
  $('diagnostics').open=mode==='archive';
  $('audioReview').open=mode==='archive';
  $('startField').hidden=$('spanField').hidden=$('listenRangeField').hidden=mode!=='archive';
  $('followLabel').hidden=mode!=='live';
  setText($('groupLabel'),mode==='live'?'当前录音':'选择录音');
  setText($('listeningHint'),mode==='live'?'实时播放最近 2 秒。录完可到「记录与复核」比较同一时间的声音。':'可播放整场音轨或指定片段，下面标明了每个播放器的范围。');
  window.workbench.sync(null,mode);
  const descriptions={overview:['运行总览','检查设备准备情况，查看当前结果并开始工作。'],live:['实时监测','识别故障声音，持续定位与追踪故障方位。'],archive:['记录与复核','按场次回听原音，核对检测结果并导出。'],replay:['离线重分析','用已有四麦录音验证诊断方案。'],device:['设备与链路','检查板端回执、四麦输入、灯环与本机状态。'],models:['模型与诊断','配置诊断方案，核对识别范围与现场校准。'],settings:['系统设置','管理网络、安装校正和录音保存策略。']};
  setText($('pageTitle'),descriptions[mode][0]);setText($('pageDescription'),descriptions[mode][1]);
  const url=new URL(location.href);url.searchParams.set('mode',mode);url.searchParams.delete('setup');
  if(sessionId)url.searchParams.set('session',sessionId);else url.searchParams.delete('session');
  if(mode==='settings'&&options.setup)url.searchParams.set('setup',options.setup);
  url.hash='';
  if(options.replace||mode===previous)history.replaceState(null,'',url.pathname+url.search);
  else history.pushState(null,'',url.pathname+url.search);
  window.operatorConsole.view(mode);
  if(mode==='settings'&&options.setup){const panel=$(options.setup+'Setup');if(panel)panel.open=true;}
  if(mode==='replay'){clearTimeout(timer);epoch++;setText($('service'),'本机离线回放');window.workbench.replayState();kick();}
  else kick(true);
}
for(const key of ['overview','live','device','archive','models','settings'])$(key+'Mode').onclick=()=>setMode(key);
document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>{
  setMode(button.dataset.view,'',button.dataset.setup?{setup:button.dataset.setup}:{});
}));
window.consoleNavigation={open:setMode};
window.addEventListener('popstate',()=>{
  const q=new URLSearchParams(location.search),target=q.get('mode');
  setMode(['overview','live','device','models','settings','archive','replay'].includes(target)?target:'overview',q.get('session')||'',{replace:true,setup:q.get('setup')});
});
$('openSavedRecording').onclick=()=>setMode('archive',selected);
$('group').onchange=()=>{choose($('group').value);if(mode==='live')$('follow').checked=false;kick(true);};
$('audioReview').addEventListener('toggle',()=>{
  if(!$('audioReview').open)views.forEach(v=>v.audio.pause());
  else kick(true);
});
$('showSeparated').onchange=()=>{if(!$('showSeparated').checked)views.filter(v=>v.index>0).forEach(v=>v.audio.pause());kick(true);};
$('refresh').onclick=()=>kick(true);$('follow').onchange=()=>kick(true);$('rate').onchange=()=>kick();
for(const id of ['maxHz','fft'])$(id).onchange=()=>kick(true);
for(const id of ['start','span','listenRange'])$(id).onchange=()=>{
  if(id==='listenRange'||$('listenRange').value==='segment')views.forEach(v=>v.audio.pause());
  kick(true);
};
$('amplitude').onchange=()=>views.forEach(v=>{if(v.data)drawWave(v);});
let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>views.forEach(draw),120);});
document.addEventListener('visibilitychange',()=>{if(!document.hidden)kick();});
document.addEventListener('acousticeye-recording-started',()=>{if(['overview','archive','replay','settings','models'].includes(mode))setMode('live');});
if(['wifi','storage','indicator'].includes(requestedView.get('setup')))setMode('settings','',{replace:true,setup:requestedView.get('setup')});
else if(['overview','live','device','models','settings','archive','replay'].includes(requestedView.get('mode')))setMode(requestedView.get('mode'),requestedView.get('session')||'',{replace:true});else setMode('overview','',{replace:true});
