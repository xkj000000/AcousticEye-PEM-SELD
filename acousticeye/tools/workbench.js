'use strict';
window.workbench = (() => {
  const el = id => document.getElementById(id);
  const states = {pending:'正在检测', review:'待现场确认', fault:'现场确认故障', normal:'现场确认正常', unavailable:'无有效结果'};
  const judgments = {fault:'故障', normal:'正常', unknown:'无法判定', background:'背景声音'};
  const reasons = {model_review_only:'公开模型候选需结合现场校准复核。', uncertain_direction:'该窗口方向未确认。',
    source_retired:'对应声源已退轨。', source_inactive:'对应声源已停止发声。', direction_changed:'结果返回前声源方向已变化。',
    source_identity_changed:'结果返回前声源轨迹已变化。', audio_gap:'窗口存在音频缺帧。',
    result_expired:'模型结果已过期。', model_timeout:'在等待期限内未取得结果。',
    joint_direction_pending:'方位尚未连续稳定，暂不发送灯位。', joint_no_site_calibration:'本场未加载现场校准，因此结果保留为模型提示。', joint_direction_ambiguous:'同类故障在多个方向出现，缺少独立的定位证据。', joint_no_spatial_evidence:'原始四麦没有形成可信的方向证据。', joint_review_only:'该方向尚未通过现场校准确认。', joint_result_stale:'结果已晚于实时亮灯时限。', joint_tonal_background:'这段声音的能量高度集中在少数窄频带，按背景干扰处理。', joint_learned_background:'背景识别模型将这段声音归为干扰。',
    result_missing:'本场已结束，未归档该窗口的结果。', recording_stopped:'结果返回时采集已停止。', out_of_order:'归档结果顺序落后于该声源的最新窗口。'};
  const showText = (id,value) => { const node=el(id); if(node.textContent!==String(value))node.textContent=value; };
  const f = (value,places=1) => Number.isFinite(value) ? value.toFixed(places) : '—';
  const percent=(value)=>Number.isFinite(value)?f(value*100,value<.01?2:1)+'%':'—';
  const range = row => f(row.start)+'–'+f(row.end)+' 秒';
  const direction = angle => {
    if(!Number.isFinite(angle))return '方向未确认';
    const degrees=(angle%360+360)%360;
    const bearings=['右侧','右前方','前方','左前方','左侧','左后方','后方','右后方'];
    return bearings[Math.round(degrees/45)%8]+' '+(Math.round(degrees)%360)+'°';
  };
  const labels={Bearing:'轴承故障',Riderbelt:'导向环故障',Piston:'活塞故障',NRV:'止回阀故障',
    LOV:'出气阀泄漏',LIV:'进气阀泄漏',Flywheel:'飞轮故障',normal:'正常',unknown:'无法判定',background:'背景声音',unknown_anomaly:'未知异常待复核'};
  const faultName = label => typeof label==='string'?label.split(',').map(value=>labels[value.trim()]||value.trim()).join('、'):'';
  const unknownFaultLabels=new Set(['','unknown','unknown_anomaly','anomaly','fault','abnormal','normal','background','other']);
  function faultType(label) {
    if(typeof label!=='string')return '故障类型待确认';
    const named=label.split(',').map(value=>value.trim()).filter(value=>!unknownFaultLabels.has(value.toLowerCase()));
    return named.length?named.map(value=>faultName(value)).join('、'):'故障类型待确认';
  }
  let currentGroup=null, liveGroup=null, currentMode='live', controlState=null, serviceError=false;
  const pointerState=new Map();
  function renderLive() {
    const hero=el('detectionHero');
    hero.hidden=!['live','overview'].includes(currentMode);
    if(hero.hidden)return;
    const preview=liveGroup?.status;
    const detected=preview?.detection;
    const settings=controlState?.settings;
    const activeModel=controlState&&!['idle','failed'].includes(controlState.state)?settings?.model:el('controlModel').value;
    const reference=preview?.live&&detected?.scope?detected.scope==='bearing_reference':activeModel==='BearingPlayback';
    let state=detected?.state||'waiting';
    if(!preview?.live)state=preview?.state==='closed'?'stopped':'waiting';
    const fresh=Number.isFinite(detected?.updated_at)&&Date.now()/1000-detected.updated_at<=1.5;
    if(preview?.live&&detected&&!fresh)state='unavailable';
    if(controlState?.state==='failed'||serviceError)state='unavailable';
    const descriptions={
      normal:['正常',reference?'当前窗口未检出目标轴承故障声。':'当前有效检测结果未发现故障声。'],
      fault:['故障',reference?'检出目标轴承故障声，正在持续更新方位。':'模型检出故障声音，正在持续定位故障源。'],
      uncertain:['暂时无法判定','当前声音证据不足，继续检测；此状态不代表正常。'],
      unavailable:['检测暂不可用','数据中断、结果过期或处理异常，请检查设备连接。'],
      stopped:['监测已停止','本场结果已保存，可展开检测记录回看。'],
      waiting:['等待监测',controlState?.state==='ready'?'设备已连接，点击「开始检测」。':
        controlState?.state==='recording'?'正在收集第一段声音，请稍候。':
        controlState?.state==='connecting'?'正在加载模型并连接设备…':'连接设备并开始检测后，这里会显示正常或故障。']
    };
    if(!descriptions[state])state='uncertain';
    /* 轮询每 0.25 秒跑一次：状态没变就不要重写属性，避免触发无谓的样式重算与动效重播 */
    if(hero.dataset.state!==state)hero.dataset.state=state;
    showText('detectionTitle',descriptions[state][0]);
    showText('detectionMessage',descriptions[state][1]);
    showText('detectionMode','实时检测结果');
    showText('detectionScope',reference?'轴承样本联调':activeModel==='Industrial'?'通用工业诊断':el('controlModel').selectedOptions[0]?.textContent||'当前诊断模型');
    showText('detectionScopeNote',reference?'识别范围：指定轴承测试音频。正常表示未检出这份目标声音。':
      '识别范围：当前模型覆盖的设备与工况；不可靠的结果显示为无法判定。');
    const directions=state==='fault'?(detected?.directions||[]).filter(item=>Number.isFinite(item.angle)):[];
    const faults=state==='fault'?(Array.isArray(detected?.faults)&&detected.faults.length?detected.faults:
      directions.length?directions:[{label:detected?.label,angle:null}]):[];
    el('detectionFault').hidden=state!=='fault';
    showText('detectionFaultType',[...new Set(faults.map(item=>faultType(item.label)))].join('、')||'故障类型待确认');
    el('detectionFaultList').hidden=faults.length<2;
    /* 轮询每 0.25 秒跑一次：内容没变就不要重建 DOM，否则列表会不停重绘、悬停态反复丢失 */
    const faultSignature=JSON.stringify(faults.length>1?faults.map(item=>[item.label,Number.isFinite(item.angle)?item.angle:null]):[]);
    if(el('detectionFaultList').dataset.signature!==faultSignature){
      el('detectionFaultList').dataset.signature=faultSignature;
      el('detectionFaultList').replaceChildren(...(faults.length>1?faults.map(item=>{
        const row=node('li');row.append(node('strong',faultType(item.label)),
          node('span',Number.isFinite(item.angle)?direction(item.angle):'方位确认中'));return row;
      }):[]));
    }
    showText('detectionDirection',state==='fault'?(directions.length?
      directions.map(item=>direction(item.angle)).join(' · '):'故障声已检出 · 方位确认中'):
      state==='normal'?'未检出故障方向':'尚无当前故障方向');
    const lamps=preview?.diagnosis?.board_led;
    const lampText={acknowledged:'灯位已由板子确认',awaiting_ack:'等待板子确认灯位',
      not_applied:'板子未确认灯位',unavailable:'灯控未连接',off:'等待板端确认方向灯熄灭'};
    if(lamps?.state==='off'&&preview?.diagnosis?.board_ack?.ok&&preview.diagnosis.board_ack.applied_mask==='000000000')
      lampText.off='板子已确认方向灯熄灭';
    showText('detectionLamp',preview?.live?(state==='unavailable'?'灯控状态待更新':lampText[lamps?.state]||'灯控待确认'):'灯环待机');
    showText('detectionUpdated',preview?.live&&Number.isFinite(detected?.age_seconds)?
      detected.age_seconds.toFixed(1)+' 秒前更新 · 方位以麦克风板为基准':'方位以麦克风板为基准');
    el('directionDial').setAttribute('aria-label',directions.length?'当前故障方向：'+directions.map(item=>direction(item.angle)).join('，'):'当前无已确认的故障方向');
    const pointers=el('directionPointers'),used=new Set();
    for(const item of directions) {
      const key=String(item.track_id??item.angle);
      used.add(key);
      let pointer=pointerState.get(key);
      if(!pointer){
        const element=node('span',undefined,'direction-pointer');
        pointers.append(element);pointer={element,angle:item.angle};pointerState.set(key,pointer);
      }
      pointer.angle+=((item.angle-pointer.angle+540)%360)-180;
      pointer.element.style.transform='rotate('+(-pointer.angle)+'deg)';
    }
    for(const [key,pointer] of pointerState)if(!used.has(key)){
      pointer.element.remove();pointerState.delete(key);
    }
  }
  function control(next,error='') {
    controlState=next;
    serviceError=Boolean(error);
    renderLive();
  }

  const pageSize=14;
  let session='', title='', records=[], selected='', page=0, previous='', lastPoll=0, controller=null, waveform=null,waveData=null;
  let replayTimer=null;
  async function get(url,options={}) {
    const response=await fetch(url,{cache:'no-store',...options});
    const body=await response.json();
    if(!response.ok)throw Error(body.error||'本地服务暂不可用');
    return body;
  }
  function node(tag,content,style) {
    const item=document.createElement(tag);
    if(content!==undefined)item.textContent=content;
    if(style)item.className=style;
    return item;
  }
  function clearDetail() {
    waveform?.abort();
    waveData=null;
    const audio=el('diagAudio');
    if(audio.hasAttribute('src')){audio.pause();audio.removeAttribute('src');audio.load();}
    audio.hidden=true;
    el('diagWaveform').hidden=true;
  }
  function sync(group,mode,force=false) {
    currentGroup=group;currentMode=mode;serviceError=false;renderLive();
    if(mode==='overview')return;
    const id=mode==='replay'||group?.kind==='review'?'':(group?.id||'');
    if(id!==session) {
      controller?.abort();controller=null;session=id;title=group?.name||'';records=[];selected='';page=0;previous='';lastPoll=0;
      el('diagFilter').value='';el('diagSource').replaceChildren(new Option('全部声源',''));
      clearDetail();
      el('diagLed').hidden=true;
      el('diagHistory').open=false;
      el('diagTechnical').open=false;
      showText('diagSession',id?'来自当前选中的录音':'按声源查看模型判断，并试听检测用的片段。');
      overview(id?'正在读取检测结果…':'等待录音。采到可用的声音后，模型会逐段检测。');
    }
    if(!id){
      if(mode==='archive')overview(group?.kind==='review'?'这组音频只有试听文件。':'选中一场录音后，这里会显示相应的检测结果。');
      else showText('diagEmpty','等待录音。采到可用的声音后，模型会逐段检测。');
      return;
    }
    if(mode==='live'&&!el('diagnostics').open)return;
    if(!id || controller || (!force&&Date.now()-lastPoll<1500))return;
    const request=new AbortController();
    controller=request;lastPoll=Date.now();
    get('/api/diagnosis?session='+encodeURIComponent(id),{signal:request.signal}).then(data=>{
      if(id!==session)return;
      const suffix=data.truncated?' · 显示最近 '+data.limit+' 段':'';
      const linked=data.input==='raw_four_joint';
      const dropped=data.dropped>0?' · 有 '+data.dropped+' 段未进入模型':'';
      showText('diagSession',(linked?'由同一段原始四麦直接定位，和试听音轨独立':'来自当前选中的录音')+suffix+dropped);
      const ledStates={acknowledged:'板子已确认灯位',awaiting_ack:'等待灯位回执',not_applied:'板子未确认灯位',unavailable:'灯控未连接'};
      const led=mode==='live'&&group?.status?.live&&ledStates[data.led?.state];
      const lamps=[...new Set(Object.values(group?.status?.diagnosis?.alarms||{}).map(alarm=>alarm.led))].filter(Number.isFinite);
      el('diagLed').hidden=!led;
      if(led)showText('diagLed',led+(lamps.length?' · '+lamps.join('、'):''));
      const signature=JSON.stringify(data.rows);
      if(signature!==previous){
        previous=signature;records=data.rows;
        const old=el('diagSource').value;
        const ids=[...new Set(records.map(row=>row.source))].sort((a,b)=>a-b);
        const choices=ids.map(source=>{
          const last=records.findLast(row=>row.source===source&&Number.isFinite(row.angle)) ||
                     records.findLast(row=>row.source===source);
          return new Option(linked?direction(last.angle??last.candidate_angle):'声源 '+source, source);
        });
        el('diagSource').replaceChildren(new Option('全部声源',''),...choices);
        if(ids.includes(Number(old)))el('diagSource').value=old;
        overview(records.length?'':group?.status?.live?'等待第一段检测结果。声音太短或分离尚未就绪时，需要再等一段。':'这场录音没有保存检测结果，可在上方回听音频。');
      }
    }).catch(error=>{
      if(id===session&&error.name!=='AbortError'){
        showText('diagSession',title+' · '+error.message);
        if(!records.length)overview('暂时无法读取诊断窗口');
      }
    }).finally(()=>{if(controller===request)controller=null;});
  }
  function result(row) {
    if(row.state==='fault')return {text:row.reference?'已定位测试样本':'现场确认故障',rank:5,tone:'fault'};
    if(row.model_judgment==='fault')return {text:row.reference?'匹配到测试样本':row.angle===null&&row.joint?'故障提示 · 方位待确认':'模型提示故障',rank:4,tone:'review'};
    if(row.state==='normal')return {text:row.reference?'正常 · 未检出目标轴承声':'正常',rank:3,tone:'normal'};
    if(row.model_judgment==='normal')return {text:'模型判定正常',rank:2,tone:'normal'};
    if(row.model_judgment==='background')return {text:'背景声音',rank:1,tone:'unavailable'};
    if(row.state==='pending')return {text:'正在检测',rank:0,tone:'pending'};
    return {text:'无法判定',rank:1,tone:'unavailable'};
  }
  function evidence(row) {
    if(row.reference&&row.state==='normal')return '本窗口未检出指定轴承测试音频，仅适用于当前联调范围。';
    if(row.reference)return '与轴承测试样本的波形相似度 '+percent(row.classifier_score??row.score)+'。';
    const hit=row.scores?.find(item=>item.crossed);
    if(row.model_judgment==='fault'&&hit)return faultName(hit.label)+' · 分值 '+percent(hit.score)+'，阈值 '+percent(hit.threshold);
    if(row.model_judgment==='normal'&&row.model_rule==='class_thresholds')return '通用模型的各项故障分值都低于各自阈值。';
    if(row.model_judgment!=='background'&&row.model_rule==='robust_score_margin'&&Number.isFinite(row.classifier_score)){
      return ['模型分值 '+percent(row.classifier_score),Number.isFinite(row.minimum_score)?'最低分值 '+percent(row.minimum_score):''].filter(Boolean).join(' · ');
    }
    return '';
  }
  const byPriority=(a,b)=>result(b).rank-result(a).rank||b.start-a.start;
  function overview(message) {
    const confirmed=records.filter(row=>row.state==='fault').length;
    const fault=records.filter(row=>row.state!=='fault'&&row.model_judgment==='fault').length;
    const normal=records.filter(row=>result(row).tone==='normal').length;
    const background=records.filter(row=>row.model_judgment==='background').length;
    const rest=records.length-confirmed-fault-normal-background;
    const reference=records.some(row=>row.reference);
    const headline=confirmed?(reference?'本场曾定位到轴承测试样本':'本场曾确认故障'):fault?(reference?'本场匹配到了轴承测试样本':'本场有模型故障提示'):normal?'已判定片段中未发现故障':'暂时没有可判定的结果';
    const counts=[confirmed?confirmed+(reference?' 段已确认测试方位':' 段现场确认故障'):'',fault?fault+(reference?' 段匹配到测试样本':' 段模型提示故障'):'',
                  normal?normal+' 段判定正常':'',background?background+' 段背景声音':'',rest?rest+' 段等待结果或无法判定':''].filter(Boolean);
    showText('diagHeadline',headline);
    showText('diagCounts',counts.join(' · '));
    const summaries=new Map();
    for(const row of records){
      const best=summaries.get(row.source);
      if(!best||byPriority(row,best)<0)summaries.set(row.source,row);
    }
    const cards=[...summaries.values()].sort(byPriority).slice(0,6).map(row=>{
      const verdict=result(row),button=node('button',undefined,'diag-source tone-'+verdict.tone);
      button.type='button';button.dataset.window=row.id;button.setAttribute('aria-pressed','false');
      button.append(node('span',row.joint?(row.angle===null?'方位待确认 · 候选 '+direction(row.candidate_angle):direction(row.angle)):'声源 '+row.source+' · '+direction(row.angle),'diag-source-location'),
                    node('strong',verdict.text),
                    node('span',faultName(row.state==='fault'?row.label:row.model_label)||range(row),'diag-source-label'));
      if(row.state==='fault'||row.model_judgment==='fault')button.append(node('span',range(row),'diag-source-time'));
      button.onclick=()=>{
        el('diagSource').value=String(row.source);el('diagFilter').value='';page=0;selected=row.id;
        render();
        el('diagDetail').scrollIntoView({block:'nearest'});
      };
      return button;
    });
    el('diagSources').replaceChildren(...cards);
    el('diagMore').hidden=summaries.size<=cards.length;
    showText('diagMore','其余声源可以在「查看全部检测片段」中筛选。');
    el('diagOverview').hidden=!records.length;
    el('diagContent').hidden=!records.length;
    el('diagEmpty').hidden=!!records.length;
    showText('diagEmpty',message);
    if(records.length)render();
  }
  function exportDiagnosis(format) {
    const source=el('diagSource').value,state=el('diagFilter').value;
    const rows=records.filter(row=>(!source||row.source===Number(source))&&(!state||row.state===state));
    if(!rows.length)return;
    const columns=['start','end','source','label','state','angle','score','model','reason'];
    const cell=value=>{
      let text=value==null?'':String(value);
      if(typeof value==='string'&&/^[=+@-]/.test(text))text="'"+text;
      return '"'+text.replaceAll('"','""')+'"';
    };
    const content=format==='json'?JSON.stringify({session,exported_at:new Date().toISOString(),scope:'current_filtered_windows',rows},null,2):
      '\ufeff'+[columns.join(','),...rows.map(row=>columns.map(key=>cell(row[key])).join(','))].join('\r\n');
    const url=URL.createObjectURL(new Blob([content],{type:format==='json'?'application/json;charset=utf-8':'text/csv;charset=utf-8'}));
    const anchor=document.createElement('a');anchor.href=url;anchor.download=(session.split('/').pop()||'diagnosis')+'-current.'+format;anchor.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  el('exportDiagnosisJson').onclick=()=>exportDiagnosis('json');
  el('exportDiagnosisCsv').onclick=()=>exportDiagnosis('csv');
  function render() {
    const source=el('diagSource').value;
    const state=el('diagFilter').value;
    const matching=records.filter(row=>(!source||row.source===Number(source))&&(!state||row.state===state));
    el('exportDiagnosisJson').disabled=el('exportDiagnosisCsv').disabled=!matching.length;
    if(!matching.some(row=>row.id===selected))selected=matching.slice().sort(byPriority)[0]?.id||'';
    for(const card of el('diagSources').children)card.setAttribute('aria-pressed',String(card.dataset.window===selected));
    if(el('diagHistory').open){timeline(matching);table(matching);}
    detail(matching.find(row=>row.id===selected));
  }
  function timeline(rows) {
    const holder=el('diagTimeline');
    holder.replaceChildren();
    if(!rows.length){showText('diagTimelineRange','');holder.append(node('p','无匹配窗口','diag-note'));return;}
    const end=Math.ceil(rows.at(-1).end);
    const start=Math.max(0,end-36);
    const duration=Math.max(1,end-start);
    showText('diagTimelineRange',start+'–'+end+' 秒');
    const shown=rows.filter(row=>row.end>start);
    const axis=node('div',undefined,'axis'), scale=node('div',undefined,'axis-line');
    axis.append(node('span','声源'),scale);
    for(let i=0;i<=4;i++)scale.append(node('span',f(start+duration*i/4,0)+'s'));
    holder.append(axis);
    for(const source of [...new Set(shown.map(row=>row.source))].sort((a,b)=>a-b)) {
      const lane=node('div',undefined,'lane'), track=node('div',undefined,'lane-track');
      lane.append(node('span',source+' 路','lane-label'),track);
      for(const row of shown.filter(row=>row.source===source)){
        const button=node('button',undefined,'timeline-dot tone-'+row.state);
        button.type='button';
        button.title=range(row)+' · '+(row.model_judgment?'模型'+judgments[row.model_judgment]+' · ':'')+states[row.state]+(row.label?' · '+row.label:'');
        button.setAttribute('aria-label','声源 '+source+' · '+button.title);
        button.setAttribute('aria-pressed',String(row.id===selected));
        button.style.left=((Math.max(start,row.start)-start)/duration*100)+'%';
        button.style.setProperty('--window',(Math.min(1,row.end-Math.max(start,row.start))/duration*100)+'%');
        button.onclick=()=>{selected=row.id;render();};
        track.append(button);
      }
      holder.append(lane);
    }
  }
  function table(rows) {
    const table=el('diagRows');table.replaceChildren();
    const ordered=rows.slice().reverse(), pages=Math.max(1,Math.ceil(rows.length/pageSize));
    page=Math.min(page,pages-1);
    if(!rows.length){const tr=node('tr'), td=node('td','无匹配窗口');td.colSpan=6;tr.append(td);table.append(tr);}
    for(const row of ordered.slice(page*pageSize,(page+1)*pageSize)){
      const tr=node('tr',undefined,row.id===selected?'active':'');
      const first=node('td'), button=node('button',range(row));
      button.type='button';button.onclick=()=>{selected=row.id;render();};first.append(button);
      const state=node('td');
      state.append(node('span',row.reference?(row.state==='fault'?'联调方位已确认':row.state==='normal'?'目标未检出':'联调待确认'):states[row.state],'pill tone-'+row.state));
      const model=node('td');
      if(row.model_judgment)model.append(node('span',judgments[row.model_judgment], 'model-mark tone-'+row.model_judgment));
      else model.textContent='—';
      const label=row.model_label||row.label;
      tr.append(first,node('td',row.source),node('td',direction(row.angle)),node('td',faultName(label)||'—'),model,state);
      table.append(tr);
    }
    el('diagPages').hidden=pages<=1;el('diagPrev').disabled=page===0;el('diagNext').disabled=page>=pages-1;
    showText('diagPage',(page+1)+' / '+pages);
  }
  function detail(row) {
    const status=el('diagStatus');
    status.className='pill'+(row?' tone-'+row.state:'');
    const verdict=row&&result(row),label=row&&faultName(row.state==='fault'?row.label:row.model_label);
    status.hidden=!row||(row.state==='review'&&row.model_judgment!=='fault')||states[row.state]===verdict.text;
    showText('diagStatus',row?(row.reference?(row.state==='fault'?'联调方位已确认':row.state==='normal'?'目标未检出':'联调待确认'):states[row.state]):'');
    showText('diagLabel',row?verdict.text+(label&&label!=='正常'?' · '+label:''):'没有符合筛选条件的片段');
    const proof=row&&evidence(row);
    el('diagEvidence').hidden=!proof;
    showText('diagEvidence',proof||'');
    el('diagTechnical').hidden=!row;
    const rule=el('diagRule');
    rule.hidden=!row?.model_rule;
    if(row?.model_rule==='class_thresholds'){
      showText('diagRule','任一故障类别分值达到该类阈值，即识别为该类故障。各类分值均低于对应阈值，模型判定为正常。');
    }else if(row?.model_rule==='robust_score_margin'){
      const score=Number.isFinite(row.minimum_score)?percent(row.minimum_score):null;
      const margin=Number.isFinite(row.minimum_margin)?f(row.minimum_margin*100,0)+' 个百分点':null;
      showText('diagRule',score&&margin?'最高分需达到 '+score+'，并领先第二名至少 '+margin+'，同时通过子窗口一致性检查。':
               '此模型按最高分、前两类分差和子窗口一致性共同判定。');
    }
    if(row?.model_rule==='reference_absence')showText('diagRule','本窗口未匹配到指定轴承测试音频，正常仅指当前联调目标未检出。');
    else if(row?.model_rule==='reference_match')showText('diagRule','匹配指定轴承测试音频后独立确认当前方位；没有可信方位时不发送灯位。');
    else if(row?.model_rule==='scene_detection')showText('diagRule','故障声存在和方位确认分别判断，方位未确认不改变已有故障声提示。');
    showText('diagWindow',row?(row.joint?direction(row.angle):'声源 '+row.source+' · '+direction(row.angle))+' · '+range(row):'');
    showText('diagLevel',Number.isFinite(row?.level)?f(row.level)+' dBFS':'—');
    showText('diagActive',Number.isFinite(row?.active)?f(row.active*100,0)+'%':'—');
    showText('diagMissing',row?.missing??'—');
    showText('diagScore',row?.model_rule?percent(row.classifier_score):f(row?.score,3));
    showText('diagModel',row?.classifier||row?.model||'');
    const reason=row?.reason&&(row.model_judgment!=='normal'||row.reason!=='model_review_only')?
      (reasons[row.reason]||'该片段需要复核。'):'';
    const unsupported=row?.uncertainty_reason==='class_or_domain_unsupported'?'声音超出模型可靠识别范围，需现场复核。':'';
    const votes=row?.classifier_votes;
    const disagreement=votes?'分类器结果有分歧。原模型：'+faultName(votes.original)+'，背景适配模型：'+faultName(votes.adapted)+'。':'';
    showText('diagReason',[reason,unsupported,disagreement].filter(Boolean).join(' '));
    showText('diagAudioNote',row?(row.audio?(row.joint?'试听这个时段的四麦原始声音':'试听模型实际听到的这段声音'):'这段检测音频当前不可回听'):'');
    const list=el('diagClassList');list.replaceChildren();
    el('diagClasses').hidden=!row?.scores?.length;
    for(const item of row?.scores||[]) {
      const li=node('li'), bar=node('progress');bar.max=1;bar.value=Math.max(0,Math.min(1,item.score));
      bar.setAttribute('aria-label',item.label+' 分值 '+percent(item.score)+'，阈值 '+percent(item.threshold));
      const scale=node('span',undefined,'class-scale');
      scale.append(bar);
      const tick=node('i');
      tick.style.left=(item.threshold*100)+'%';
      tick.title='阈值 '+percent(item.threshold);
      scale.append(tick);
      const mark=node('span',item.crossed?'已达':'未达',item.crossed?'class-hit':'class-miss');
      li.append(node('span',faultName(item.label)),scale,node('span',percent(item.score)+' / '+percent(item.threshold)),mark);
      list.append(li);
    }
    const url=row?.audio&&'/api/full-audio?id='+encodeURIComponent(row.audio);
    const audio=el('diagAudio');
    if(url&&audio.getAttribute('src')===url)return;
    clearDetail();
    if(!url)return;
    audio.hidden=false;audio.src=url;
    const task=new AbortController();waveform=task;
    get('/api/analysis?'+new URLSearchParams({id:row.audio,start:'0',span:'2',fft:'1024',max_hz:'4000'}),
        {signal:task.signal}).then(data=>{
      if(waveform!==task||selected!==row.id)return;
      waveData=data.waveform;
      if(el('diagTechnical').open)plot(waveData);
    }).catch(()=>{});
  }
  function plot(wave) {
    const canvas=el('diagWaveform');canvas.hidden=false;
    const width=canvas.clientWidth, height=canvas.clientHeight, dpr=devicePixelRatio||1;
    canvas.width=Math.max(1,width*dpr);canvas.height=Math.max(1,height*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
    const half=height/2, count=wave.min.length;
    const scale=Math.max(.01,...wave.max,...wave.min.map(v=>-v));
    ctx.strokeStyle='#d7e0ec';ctx.beginPath();ctx.moveTo(0,half);ctx.lineTo(width,half);ctx.stroke();
    ctx.strokeStyle='#2fae9d';ctx.beginPath();
    for(let i=0;i<count;i++){
      const x=width*i/Math.max(1,count-1);
      ctx.moveTo(x,half-wave.min[i]/scale*(half-5));ctx.lineTo(x,half-wave.max[i]/scale*(half-5));
    }
    ctx.stroke();
  }
  for(const id of ['diagSource','diagFilter'])el(id).onchange=()=>{page=0;render();};
  el('diagHistory').ontoggle=()=>{if(el('diagHistory').open)render();};
  el('diagTechnical').ontoggle=()=>{if(el('diagTechnical').open&&waveData)plot(waveData);};
  el('diagPrev').onclick=()=>{page--;render();};
  el('diagNext').onclick=()=>{page++;render();};
  el('diagAudio').onplay=()=>document.querySelectorAll('#panels audio').forEach(audio=>audio.pause());

  async function replayState() {
    clearTimeout(replayTimer);
    if(el('replayView').hidden)return;
    try {
      const data=await get('/api/replay');
      updateReplay(data.job);
    }catch(error){showText('replayState',error.message);}
  }
  function updateReplay(job) {
    const messages={receiving:'正在读取原始四麦 WAV…',running:'正在检测并定位故障声…',complete:'检测与定位已完成',failed:'回放失败'};
    const running=job?.state==='receiving'||job?.state==='running';
    const result=el('replayResult');
    result.hidden=!job?.session;
    if(job?.session)result.href='/?mode=archive&session='+encodeURIComponent(job.session);
    el('replayRun').disabled=running;
    showText('replayState',job?(messages[job.state]+(job.error?' · '+job.error:'')+(job.trimmed_samples?' · 末尾按设备帧截齐':'')):'等待选择录音');
    el('replayLogPanel').hidden=!job?.log?.length;
    showText('replayLog',job?.log?.join('\n')||'');
    if(running&&!el('replayView').hidden)replayTimer=setTimeout(replayState,1250);
  }
  el('replayDataset').onchange=()=>{
    const air=el('replayDataset').value==='AirCompressor';
    const limited=['Industrial','BearingPlayback','JointAirCompressor','RobustAirCompressor'];
    for(const option of el('replayModel').options)option.disabled=!air&&limited.includes(option.value);
    if(!air&&limited.includes(el('replayModel').value))el('replayModel').value='Ensemble';
  };
  el('replayForm').onsubmit=async event=>{
    event.preventDefault();
    const file=el('replayFile').files[0];
    if(!file)return;
    if(file.size>128*1024*1024){showText('replayState','WAV 超过 128 MiB');return;}
    el('replayRun').disabled=true;el('replayResult').hidden=true;
    showText('replayState','正在读取原始四麦 WAV…');
    const q=new URLSearchParams({dataset:el('replayDataset').value,sources:el('replaySources').value,model:el('replayModel').value});
    try {
      const result=await get('/api/replay?'+q,{method:'POST',body:file,headers:{'Content-Type':'application/octet-stream'}});
      updateReplay(result);
    }catch(error){showText('replayState',error.message);el('replayRun').disabled=false;}
  };
  el('diagnostics').addEventListener('toggle',()=>{if(el('diagnostics').open)sync(currentGroup,currentMode,true);});
  return {sync,live:(group,mode)=>{liveGroup=group;currentMode=mode;renderLive();},replayState,direction,faultType,control,serviceUnavailable:()=>{serviceError=true;renderLive();},pauseAudio:()=>el('diagAudio').pause()};
})();
