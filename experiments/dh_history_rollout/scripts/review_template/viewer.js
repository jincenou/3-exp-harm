'use strict';
(() => {
const D=window.HISTORY_DATA, $=id=>document.getElementById(id), v=$('video');
const names={input:'input 原输入',A0:'A0 无历史',A1:'A1 GT 历史',A2:'A2 原输入历史',A3:'A3 自身历史',restart:'晚起点重启',clean:'干净分支',perturb:'扰动分支',sham:'零扰动分支'};
const colors={input:'#77868a',A0:'#2476b3',A1:'#008b70',A2:'#c68b17',A3:'#b85b9e',restart:'#ce6438',clean:'#008b70',perturb:'#ae6427',sham:'#667680'};
const main=['input','A0','A1','A2','A3'], pending=new Map();
const state={group:null,chunk:null,mode:'main',position:0,metric:'lpips',region:'full',comparison:'absolute',axis:'seconds',generation:0,raf:0,seekPosition:null};
const valid=n=>typeof n==='number'&&Number.isFinite(n), fmt=(n,k=4)=>valid(n)?n.toFixed(k):'N/A';
function media(){return state.group?.media[state.mode];}
function frame(){return state.chunk?.frames[state.position];}
function showStatus(s){$('status').textContent=s;}
function loadChunk(g){
 if(window.HISTORY_CHUNKS[g.id])return Promise.resolve(window.HISTORY_CHUNKS[g.id]);
 if(pending.has(g.id))return pending.get(g.id);
 const promise=new Promise((resolve,reject)=>{const s=document.createElement('script');s.src=g.chunk;s.onload=()=>window.HISTORY_CHUNKS[g.id]?resolve(window.HISTORY_CHUNKS[g.id]):reject(new Error('分片内容缺失'));s.onerror=()=>{pending.delete(g.id);s.remove();reject(new Error('本地分片加载失败'));};document.head.append(s);});
 pending.set(g.id,promise);return promise;
}
function scenes(){const old=$('scene').value;const all=[...new Set(D.groups.filter(g=>g.split===$('split').value).map(g=>g.scene))];$('scene').replaceChildren(...all.map(x=>new Option(x,x)));if(all.includes(old))$('scene').value=old;}
function pickGroup(){return D.groups.find(g=>g.split===$('split').value&&g.scene===$('scene').value&&g.step===Number($('step').value)&&g.edit===$('edit').value);}
async function selectGroup(){
 stop();v.pause();state.generation++;const generation=state.generation;state.group=pickGroup();state.chunk=null;state.position=0;
 if(!state.group){showStatus('该筛选组合没有数据');return;}
 const g=state.group;showStatus('正在读取逐帧测量…');$('sequenceInfo').textContent=`${g.scene} · CAM_FRONT · ${g.count} 次真实曝光 · ${g.seconds.toFixed(2)} 秒 · 1 个采集 log`;
 try {const data=await loadChunk(g);if(generation!==state.generation)return;state.chunk=data;showStatus(g.metrics_complete?'指标已完成':'该条件指标尚未完成');loadMedia();refreshAll();}
 catch(e){if(generation===state.generation){showStatus(e.message);$('mediaState').hidden=false;$('mediaState').textContent=e.message;}}
}
function loadMedia(){
 v.pause();stop();const m=media();$('mainMode').setAttribute('aria-pressed',String(state.mode==='main'));$('diagnosticMode').setAttribute('aria-pressed',String(state.mode==='diagnostic'));
 $('mediaTitle').textContent=state.mode==='main'?'同曝光修复对照':'局部历史扰动的后续影响';
 $('mediaHint').textContent=state.mode==='main'?'input · GT · A0 无历史 · A1 GT 历史 · A2 原输入历史 · A3 自身历史':'input · 干净分支 · 扰动分支 · RGB 绝对差分 × 8（固定增益）';
 $('witnessBox').hidden=!m?.witness;if(m?.witness)$('witness').src=m.witness;
 $('mediaState').hidden=false;$('mediaState').textContent=m?'正在载入视频…':'此条件视频尚未导出，逐帧指标仍可查看。';
 $('play').disabled=!m;$('fullscreen').disabled=!m;$('videoDownload').setAttribute('aria-disabled',String(!m));
 if(m){$('videoDownload').href=m.file;$('videoDownload').textContent=location.protocol==='file:'?'打开原始 MP4':'下载原始 MP4';$('videoDownload').title=location.protocol==='file:'?'在新标签打开原视频，可用浏览器另存为保存':'保存原始 MP4 文件';if(location.protocol==='file:')$('videoDownload').removeAttribute('download');else $('videoDownload').setAttribute('download','');v.src=v.canPlayType('video/mp4;codecs="avc1.42E01E"')?m.file:(m.preview||m.file);v.playbackRate=Number($('rate').value);state.seekPosition=state.position;v.load();}
 else{v.removeAttribute('src');v.load();$('videoDownload').removeAttribute('href');}
}
function localIndex(){const m=media(),f=frame();return m&&f?m.frame_indices.indexOf(f.index):-1;}
function seekPosition(position){
 if(!state.chunk)return;state.position=Math.max(0,Math.min(state.chunk.frames.length-1,position));
 const m=media(),i=localIndex();if(m&&i>=0&&v.readyState>=1){state.seekPosition=null;v.currentTime=m.presentation_timestamps_seconds[i]+.0002;}
 else if(m&&i<0){v.pause();$('mediaState').hidden=false;$('mediaState').textContent='当前曝光在扰动观察窗口之外；可切回六图对照。';}
 refreshAll();
}
function syncVideo(){const m=media();if(!m||!state.chunk)return;let i=0;for(let j=1;j<m.frame_indices.length;j++){if(m.presentation_timestamps_seconds[j]<=v.currentTime+.00005)i=j;else break;}const pos=state.chunk.frames.findIndex(f=>f.index===m.frame_indices[i]);if(pos>=0&&pos!==state.position){state.position=pos;refreshAll();}}
function stop(){if(state.raf)cancelAnimationFrame(state.raf);state.raf=0;}
function loop(){syncVideo();if(!v.paused&&!document.hidden)state.raf=requestAnimationFrame(loop);else state.raf=0;}
v.addEventListener('loadeddata',()=>{if(!media())return;$('mediaState').hidden=true;if(state.seekPosition!==null)seekPosition(state.seekPosition);else refreshAll();});
v.addEventListener('seeked',()=>{if(localIndex()>=0)$('mediaState').hidden=true;syncVideo();});
v.addEventListener('play',()=>{$('play').textContent='暂停';stop();loop();});
v.addEventListener('pause',()=>{$('play').textContent='播放';stop();});v.addEventListener('ended',()=>{syncVideo();$('play').textContent='播放';stop();});
v.addEventListener('error',()=>{if(media()){$('mediaState').hidden=false;$('mediaState').textContent='视频载入失败，请检查 media 目录是否完整；也可直接下载视频。';}});
document.addEventListener('visibilitychange',()=>{if(document.hidden){v.pause();stop();}});
function metricValue(f,method,metric=state.metric){const d=f.metrics[method]?.[state.region];if(!d)return null;return d[metric==='lpips'&&state.region!=='full'?'lpips_spatial':metric]??null;}
function xValue(f){return f[state.axis==='seconds'?'seconds':'feedback'];}
function series(){
 if(!state.chunk)return[];
 if(['output_mae','perturb_lpips'].includes(state.metric)){
  return ['perturb_minus_clean','clean_minus_sham'].map((cmp,i)=>({name:i?'clean − sham':'perturb − clean',color:i?colors.sham:colors.perturb,values:state.chunk.frames.map(f=>{const d=state.chunk.diagnostics.find(d=>d.frame_index===f.index&&d.comparison===cmp);return{f,x:xValue(f),y:d?(state.metric==='output_mae'?d.difference_regions.full.output_mae:d.gt_metric_increments.lpips):null};})}));
 }
 const methods=state.comparison==='absolute'?main:[state.comparison];
 return methods.map(method=>({name:state.comparison==='absolute'?names[method]:`A3 − ${method}`,color:colors[method],values:state.chunk.frames.map(f=>{
  let y=metricValue(f,method);if(state.comparison!=='absolute'){const a=metricValue(f,'A3');const restartStart=Math.floor(state.chunk.frames.length/2)+4;if(f.position<4||(method==='restart'&&f.position<restartStart)||!valid(a)||!valid(y))y=null;else y=a-y;}
  return {f,x:xValue(f),y};})}));
}
let chartBounds=null;
function plot(){
 const c=$('plot'),rect=c.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);c.width=Math.round(rect.width*dpr);c.height=Math.round(rect.height*dpr);const ctx=c.getContext('2d');ctx.scale(dpr,dpr);
 const w=rect.width,h=rect.height,pad={left:w<420?51:63,right:15,top:20,bottom:39},sw=w-pad.left-pad.right,sh=h-pad.top-pad.bottom;
 const ss=series(),points=ss.flatMap(s=>s.values).filter(p=>valid(p.y));$('chartEmpty').hidden=points.length>0;
 $('legend').replaceChildren(...ss.map(s=>{const e=document.createElement('span'),i=document.createElement('i');i.style.background=s.color;e.append(i,document.createTextNode(s.name));return e;}));
 const xs=state.chunk?.frames.map(xValue)||[0,1];let xmin=Math.min(...xs),xmax=Math.max(...xs);if(xmin===xmax)xmax=xmin+1;
 let ymin=points.length?Math.min(...points.map(p=>p.y)):0,ymax=points.length?Math.max(...points.map(p=>p.y)):1;
 if(state.comparison!=='absolute'||state.metric==='perturb_lpips'){ymin=Math.min(ymin,0);ymax=Math.max(ymax,0);}const yp=(ymax-ymin||.01)*.08;ymin-=yp;ymax+=yp;
 const xp=x=>pad.left+(x-xmin)/(xmax-xmin)*sw, ypfn=y=>pad.top+(ymax-y)/(ymax-ymin)*sh;
 chartBounds={left:pad.left,right:pad.left+sw,xmin,xmax};ctx.font='11px system-ui';ctx.lineWidth=1;
 for(let i=0;i<=4;i++){const y=ymin+(ymax-ymin)*i/4,cy=ypfn(y);ctx.strokeStyle='#e5eceb';ctx.beginPath();ctx.moveTo(pad.left,cy);ctx.lineTo(w-pad.right,cy);ctx.stroke();ctx.fillStyle='#64747a';ctx.textAlign='right';ctx.fillText(y.toFixed(Math.max(Math.abs(ymin),Math.abs(ymax))<.02?4:Math.max(Math.abs(ymin),Math.abs(ymax))<1?3:1),pad.left-7,cy+4);}
 for(let i=0;i<=4;i++){const x=xmin+(xmax-xmin)*i/4;ctx.textAlign='center';ctx.fillText(state.axis==='seconds'?x.toFixed(2):Math.round(x),xp(x),h-20);}
 ctx.fillStyle='#64747a';ctx.fillText(state.axis==='seconds'?'真实经过时间 / 秒':'A3 连续反馈次数（前四帧为 0）',pad.left+sw/2,h-3);
 for(const f of state.chunk?.frames||[]){if(f.events.length){ctx.strokeStyle='#cf8b4730';ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(xp(xValue(f)),pad.top);ctx.lineTo(xp(xValue(f)),pad.top+sh);ctx.stroke();}}
 ctx.setLineDash([]);if(ymin<0&&ymax>0){ctx.strokeStyle='#899b9e';ctx.beginPath();ctx.moveTo(pad.left,ypfn(0));ctx.lineTo(w-pad.right,ypfn(0));ctx.stroke();}
 ss.forEach((s,si)=>{ctx.strokeStyle=s.color;ctx.lineWidth=si===4?2:1.4;ctx.setLineDash(si===0?[4,2]:[]);ctx.beginPath();let started=false;for(const p of s.values){if(!valid(p.y)){started=false;continue;}if(started)ctx.lineTo(xp(p.x),ypfn(p.y));else ctx.moveTo(xp(p.x),ypfn(p.y));started=true;}ctx.stroke();});ctx.setLineDash([]);
 if(frame()){ctx.strokeStyle='#007f82';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(xp(xValue(frame())),pad.top);ctx.lineTo(xp(xValue(frame())),pad.top+sh);ctx.stroke();}
}
function refreshAll(){
 if(!state.chunk)return;const f=frame(),m=media();$('frame').max=state.chunk.frames.length-1;$('frame').value=state.position;$('frame').setAttribute('aria-valuetext',`第 ${state.position+1} 次曝光，共 ${state.chunk.frames.length} 次`);$('frameLabel').textContent=`${state.position+1} / ${state.chunk.frames.length}`;
 $('timeLabel').textContent=`${f.seconds.toFixed(3)} 秒 · 索引 ${f.index}`;$('feedbackLabel').textContent=f.feedback?`连续反馈 ${f.feedback} 次`:'无历史启动';$('objectsLabel').textContent=`插入对象 ${f.inserted} 个`;
 const ev=f.events.length?f.events.map(e=>typeof e==='string'?e:JSON.stringify(e)).join(' · '):'无已登记对象事件';$('eventLabel').textContent=ev.length>200?ev.slice(0,200)+'…':ev;$('eventLabel').title=ev;
 if(state.mode==='diagnostic'&&m){const fork=m.intervention.fork_position,lag=state.position-fork;$('feedbackLabel').textContent=lag<0?'扰动前':`扰动后 ${lag} 步 · ${lag>=4?'原受扰图已离开缓存':'原受扰图仍在缓存'}`;}
 $('tableCaption').textContent=`当前曝光 · ${f.token} · ${$('region').selectedOptions[0].textContent}`;
 $('metricsBody').replaceChildren(...D.methods.filter(method=>f.metrics[method]).map(method=>{const tr=document.createElement('tr');if(method==='A3')tr.className='highlight';const label=document.createElement('td');label.textContent=names[method];tr.append(label);for(const metric of ['psnr','ssim','lpips','twe_l1','valid_fraction_of_frame']){const td=document.createElement('td');td.textContent=fmt(metricValue(f,method,metric),metric==='psnr'?2:4);tr.append(td);}return tr;}));
 const perturb=['output_mae','perturb_lpips'].includes(state.metric);$('region').disabled=perturb;$('comparison').disabled=perturb;
 $('metricNote').textContent=perturb?'扰动曲线显示整图差异；原受扰图在分叉后第 4 步退出历史缓存。输出差异与 GT 误差增量分别解释。':state.comparison==='absolute'?'绝对值包含前四帧启动。区域 LPIPS 是空间图均值；N/A 不计作零误差。':`同曝光配对值，排除对应分支无历史启动。${['psnr','ssim'].includes(state.metric)?'正值表示 A3 更好。':'正值表示 A3 的该项数值更大；LPIPS / TWE 正值为更差。'}`;
 $('curveLinks').replaceChildren(...state.group.curves.map(p=>{const a=document.createElement('a');a.href=p.file;a.textContent=p.name;a.target='_blank';a.rel='noopener';return a;}));if(!state.group.curves.length)$('curveLinks').textContent='此条件静态曲线尚未生成。';plot();
}
$('split').addEventListener('change',()=>{scenes();selectGroup();});for(const id of ['scene','step','edit'])$(id).addEventListener('change',selectGroup);
for(const id of ['metric','region','comparison','axis'])$(id).addEventListener('change',()=>{state[id]=$(id).value;refreshAll();});
for(const mode of ['main','diagnostic'])$(mode+'Mode').addEventListener('click',()=>{state.mode=mode;loadMedia();if(mode==='diagnostic'&&media()){const first=state.chunk.frames.findIndex(f=>f.index===media().frame_indices[0]);state.position=first;state.seekPosition=first;}refreshAll();});
$('frame').addEventListener('input',()=>{v.pause();seekPosition(Number($('frame').value));});$('previous').onclick=()=>{v.pause();seekPosition(state.position-1);};$('next').onclick=()=>{v.pause();seekPosition(state.position+1);};
$('play').onclick=async()=>{if(!media())return;if(v.paused){if(localIndex()<0)seekPosition(state.chunk.frames.findIndex(f=>f.index===media().frame_indices[0]));try{await v.play();}catch(e){showStatus('浏览器未能播放：'+e.message);}}else v.pause();};
$('rate').onchange=()=>{v.playbackRate=Number($('rate').value);};$('fullscreen').onclick=async()=>{const box=$('mediaBox');if(document.fullscreenElement)await document.exitFullscreen();else if(box.requestFullscreen)await box.requestFullscreen().catch(()=>box.classList.toggle('expanded'));else box.classList.toggle('expanded');};
$('plot').addEventListener('click',e=>{if(!chartBounds||!state.chunk)return;const rect=$('plot').getBoundingClientRect(),b=chartBounds,x=b.xmin+(e.clientX-rect.left-b.left)/(b.right-b.left)*(b.xmax-b.xmin);let pos=0;state.chunk.frames.forEach((f,i)=>{if(Math.abs(xValue(f)-x)<Math.abs(xValue(state.chunk.frames[pos])-x))pos=i;});v.pause();seekPosition(pos);});
$('exportCsv').onclick=()=>{if(!state.chunk)return;const cols=['scene','split','step','edit','frame_index','timestamp_us','relative_time_s','feedback_count','region','method',...D.metric_fields],lines=[cols.join(',')];for(const f of state.chunk.frames)for(const method of D.methods)if(f.metrics[method]){const row=[state.group.scene,state.group.split,state.group.step,state.group.edit,f.index,f.timestamp_us,f.seconds,f.feedback,state.region,method,...D.metric_fields.map(m=>metricValue(f,method,m))];lines.push(row.map(x=>x==null?'':String(x)).join(','));}const blob=new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=state.group.id+'_'+state.region+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
function defaults(){const ready=D.groups.find(g=>g.split==='test'&&g.metrics_complete)||D.groups.find(g=>g.metrics_complete)||D.groups[0];$('split').value=ready.split;scenes();$('scene').value=ready.scene;$('step').value=ready.step;$('edit').value=ready.edit;state.mode='main';state.metric='lpips';state.region='full';state.comparison='absolute';state.axis='seconds';for(const id of ['metric','region','comparison','axis'])$(id).value=state[id];$('rate').value='1';selectGroup();}
$('reset').onclick=defaults;document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','BUTTON','TEXTAREA','A','SUMMARY'].includes(document.activeElement?.tagName))return;if(e.code==='Space'){e.preventDefault();$('play').click();}else if(e.key==='ArrowLeft'){e.preventDefault();$('previous').click();}else if(e.key==='ArrowRight'){e.preventDefault();$('next').click();}else if(e.key==='Escape')$('mediaBox').classList.remove('expanded');});
new ResizeObserver(()=>{if(state.chunk)plot();}).observe($('plot').parentElement);$('coverage').textContent=`${D.groups.length} 个条件 · ${D.groups.reduce((n,g)=>n+Object.keys(g.media).length,0)} 段视频`;$('generated').textContent=D.generated_utc;defaults();
})();
