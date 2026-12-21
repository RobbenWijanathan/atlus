'use strict';
const $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d');
const live=location.protocol==='http:' && ['127.0.0.1','localhost'].includes(location.hostname);
const models={N:'ANN',G:'GNN',C:'CNN',T:'CatBoost'};
const menus=[...document.querySelectorAll('nav button')];
const knobs=[
 ['degree','Mean degree',2,4,.01],['centers','Centers',1,5],['density','Clustering',0,100],
 ['rings','Rings',0,3],['radial','Spokes',0,100],['axes','Alignment',0,100],
 ['warp','Irregularity',0,100],['branches','Branching',0,100],['direction','One-way %',0,70]];
const presets=[[2.9,1,55,2,60,10,85,40,3],[2.9,4,90,0,60,10,85,40,3],
 [2.2,1,55,0,60,10,85,95,3],[3.5,1,55,0,60,98,5,40,3]];
const profiles={};
const spatial=()=>+$('count').value===1;
const fromCity=()=>spatial()&&$('preset').selectedIndex===4;
const layoutName=()=>metro()?$('count').value+' regions':spatial()?(fromCity()?'City-inspired':$('preset').value):'Network';
$('knobs').innerHTML=knobs.map(([id,label,min,max,step=1],i)=>
 '<label>'+label+'<output id="'+id+'Out"></output><input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+presets[0][i]+'"></label>').join('');
const settings=['network','structure','links','nodes','preset','reference',...knobs.map(k=>k[0]),'seed','km','level','pattern'];
let mode='crop',result={},drawing,zoom=1,dx=0,dy=0,drag,center,extent,online=false;
const fmt=x=>x==null?'—':x.toFixed(2);
const set=(id,s)=>$(id).textContent=s;
const maps={...samples};
for(const [key,detail] of Object.entries(vicinity))maps[key]={...library[key],...detail};
let preferred='jakarta__indonesia',backPath;
function fillMaps(){
 const query=$('search').value.trim().toLowerCase(),source=$('source').value;
 const found=Object.values(maps).filter(c=>(source==='all'||source===c.kind)&&
   (c.place+' '+c.title).toLowerCase().includes(query)).sort((a,b)=>a.place.localeCompare(b.place)||a.area-b.area);
 $('network').replaceChildren(...found.map(c=>new Option(c.place+' · '+fmt(c.area)+' km² · '+(c.kind==='crop'?'C1':'Major roads'),c.key)));
 if(found.some(c=>c.key===preferred))$('network').value=preferred;
 $('search').placeholder='Search '+new Set(Object.values(maps).map(c=>c.place)).size+' cities';
}
$('search').oninput=$('source').onchange=()=>{fillMaps();preview()};
$('backdrop').onclick=()=>{
 const on=$('backdrop').getAttribute('aria-pressed')!=='true';
 $('backdrop').setAttribute('aria-pressed',String(on));
 paint();
};
function render(){
 const arm=$('arm').value,ref=result.ref;
 const data=Object.entries(models).map(([k,name])=>{
   const p=result.pred?.[arm+'-'+k];
   return [name,p?.[0],p?.[1],p && ref?Math.abs(p[0]-ref.service):null];
 });
 $('comparison').hidden=!ref||!result.pred;
 if(ref && result.pred)drawErrors();
 const best=Math.min(...data.map(r=>r[3]??Infinity));
 data.push(['SUMO',ref?.service,ref?.completion,null]);
 $('rows').innerHTML=data.map(([name,s,c,err])=>'<tr class="'+(name==='SUMO'?'ref':'')+'"><td>'+name+'</td><td>'+fmt(s)+'</td><td>'+fmt(c)+(c!=null?'%':'')+'</td><td class="'+(err===best?'best':'')+'">'+fmt(err)+'</td></tr>').join('');
 $('runInfo').hidden=!ref;
 if(ref)set('runSummary',(result.recorded?'Recorded':'Live')+' · '+(ref.counts.arrived||0).toLocaleString()+' of '+ref.offered.toLocaleString()+' trips completed');
 const failures=Object.entries(ref?.counts||{}).filter(([name,n])=>name!=='arrived' && n>0);
 set('accounting',failures.map(([name,n])=>n.toLocaleString()+' '+({no_path:'no route',unsnappable:'outside road access',unfinished:'unfinished'}[name]||name.replaceAll('_',' '))).join(' · '));

}
function reset(){zoom=1;dx=dy=0;paint()}
function map(data,area,title){
 drawing=data;
 set('title',title);
 $('mapInfo').hidden=!data;
 set('type',mode==='crop'?(data?.kind==='catalog'?'Major roads only · Exploratory':'C1 validation'):'Generated network');
 $('backdrop').hidden=!data?.back;
 backPath=data?.back?new Path2D(data.back):null;
 set('credit',mode==='crop'?'© OpenStreetMap contributors':'');
 if(data){
   let a=Infinity,b=Infinity,c=-Infinity,d=-Infinity;
   for(const road of data.roads)for(const [x,y] of road){a=Math.min(a,x);b=Math.min(b,y);c=Math.max(c,x);d=Math.max(d,y)}
   center=[(a+c)/2,(b+d)/2];extent=[c-a,d-b];
   if(data.km){center=[0,0];extent=[data.km*1000,data.km*1000]}
 }
 reset();
}
const flowToggle=$('flowToggle'),flow=$('flow'),ink=flow.getContext('2d');
const still=matchMedia('(prefers-reduced-motion: reduce)');
let animateRoads=!still.matches,frame;
still.onchange=()=>{animateRoads=!still.matches;paint()};
flowToggle.onclick=()=>{animateRoads=!animateRoads;paint()};

// The sign selects a permitted arc. Interpolate the partial endpoints in travel order.
function traceRoads(roads,[first,last,...ids],emit){
 let distance=0;
 ids.forEach((id,index)=>{
   const road=roads[Math.abs(id)-1];
   const pts=id<0?road.slice().reverse():road;
   const lengths=pts.slice(1).map(([x,y],j)=>Math.hypot(x-pts[j][0],y-pts[j][1]));
   const full=lengths.reduce((a,b)=>a+b,0);
   const start=index===0?first*full:0,end=index===ids.length-1?last*full:full;
   let offset=0;
   lengths.forEach((len,j)=>{
     const a=Math.max(0,start-offset),b=Math.min(len,end-offset);
     if(b>a){
       const [x,y]=pts[j],[u,v]=pts[j+1];
       const sx=(u-x)/len,sy=(v-y)/len;
       emit(x+a*sx,y+a*sy,x+b*sx,y+b*sy,distance,b-a);
       distance+=b-a;
     }
     offset+=len;
   });
 });
 return distance;
}
const styles={
 Inbound:{ms:5300,color:[255,152,42]},
 Cross:{ms:6800,color:[167,104,255]},
 Local:{ms:3200,color:[20,228,143]},
 Distributed:{ms:4900,color:[0,171,255]}
};
function startFlow(roads,paths,scale,weight,pattern){
 const style=styles[pattern];
 flow.dataset.pattern=pattern;
 flowToggle.title=pattern+' · Illustrative routes, independent of SUMO';
 flow.width=canvas.width;flow.height=canvas.height;
 const matrix=ctx.getTransform(),ratio=devicePixelRatio||1;
 ink.setTransform(matrix);
 ink.lineWidth=weight;ink.lineCap='round';ink.lineJoin='round';
 const bins=Array.from({length:192},()=>new Path2D());
 // Move continuously through each junction. A gap at the end lets the tail fade
 // before the next pulse starts. Time is decorative, not simulated travel time.
 paths.forEach((path,i)=>{
   const segments=[];
   const length=traceRoads(roads,path,(...s)=>segments.push(s));
   if(!length)return;
   const offset=(i*.618034)%1;
   for(const [x,y,u,v,dist,len] of segments){
     const a=(x-center[0])*scale,b=(center[1]-y)*scale;
     const sx=(u-x)*scale,sy=(y-v)*scale;
     const n=Math.ceil(len/length*.74*bins.length);
     for(let k=0;k<n;k++){
       const phase=offset+.74*(dist+len*(k+.5)/n)/length;
       const bin=bins[Math.floor((phase%1)*bins.length)];
       bin.moveTo(a+sx*k/n,b+sy*k/n);bin.lineTo(a+sx*(k+1)/n,b+sy*(k+1)/n);
     }
   }
 });
 let last=-Infinity;
 function tick(time){
   frame=requestAnimationFrame(tick);
   if(time-last<30)return;
   last=time;
   ink.clearRect(-matrix.e/ratio,-matrix.f/ratio,flow.width/ratio,flow.height/ratio);
   const phase=(time/style.ms)%1;
   // Paint tails before crests on shared links.
   for(let step=48;step>=0;step--){
     const i=(Math.floor(phase*bins.length)-step+bins.length)%bins.length;
     const t=(step+phase*bins.length%1)/49;
     const glow=Math.exp(-((t-.13)**2)/.006);
     ink.globalAlpha=.98*Math.min(1,t/.075)*(.5+.5*Math.cos(Math.PI*t));
     ink.strokeStyle='rgb('+style.color.map(c=>Math.round(c+(255-c)*glow)).join(',')+')';
     ink.stroke(bins[i]);
   }
 }
 tick(performance.now());
}
function paint(){
 const w=canvas.clientWidth,h=canvas.clientHeight,r=devicePixelRatio||1;
 canvas.width=w*r;canvas.height=h*r;ctx.scale(r,r);
 $('scale').hidden=!drawing;
 const paths=drawing?.paths||flowBank[drawing?.key]?.paths;
 flowToggle.hidden=!paths?.length;
 flowToggle.setAttribute('aria-pressed',String(animateRoads));
 cancelAnimationFrame(frame);flow.hidden=!paths?.length||!animateRoads;
 if(!drawing)return;
 const scale=zoom*Math.min(.84*w/extent[0],Math.max(100,h-226)/extent[1]);
 ctx.translate(w/2+dx,h/2+33+dy);
 ctx.lineCap=ctx.lineJoin='round';
 if(backPath){
   if($('backdrop').getAttribute('aria-pressed')==='true'){
     ctx.save();ctx.scale(scale,-scale);ctx.strokeStyle='#b9d9df40';ctx.lineWidth=1/scale;ctx.stroke(backPath);ctx.restore();
   }
   const size=drawing.km*1000*scale;
   ctx.save();ctx.fillStyle='#0b29324a';ctx.fillRect(-size/2,-size/2,size,size);
   ctx.strokeStyle='#d9f6f781';ctx.setLineDash([4,5]);ctx.lineWidth=1;ctx.strokeRect(-size/2,-size/2,size,size);ctx.restore();
 }
 ctx.beginPath();

 for(const road of drawing.roads){
   road.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo']((x-center[0])*scale,(center[1]-y)*scale));
 }
 const weight=Math.min(5,Math.max(1.3,52/Math.sqrt(drawing.roads.length))*Math.sqrt(zoom));
 ctx.strokeStyle='#07303a';ctx.lineWidth=weight+2;ctx.stroke();
 ctx.strokeStyle='#87d9cb';ctx.lineWidth=weight;ctx.stroke();
 if(drawing.stats?.regions){
   drawing.stats.regions.forEach((region,i)=>{
     ctx.beginPath();
     drawing.roads[i].forEach(([x,y],j)=>ctx[j?'lineTo':'moveTo']((x-center[0])*scale,(center[1]-y)*scale));
     ctx.lineWidth=weight+(region===-1?2:region===selected?1:0);
     ctx.strokeStyle=region===-1?'#ffffff':localColors[region]||'#ffc559';
     ctx.stroke();
   });
 }
 if(drawing.crossings){
   ctx.beginPath();
   for(const i of drawing.crossings) drawing.roads[i].forEach(([x,y],j)=>
     ctx[j?'lineTo':'moveTo']((x-center[0])*scale,(center[1]-y)*scale));
   ctx.strokeStyle='#ffc559';ctx.lineWidth=weight+1.7;ctx.stroke();
   for(const [i,sign] of Object.entries(drawing.directions)){
     const road=drawing.roads[i],j=Math.floor((road.length-1)/2);
     const [x,y]=road[j],[u,v]=road[j+1];
     const half=road.length%2?1:.5;
     const size=Math.min(8,Math.max(2.5,scale*Math.hypot(road[0][0]-road.at(-1)[0],road[0][1]-road.at(-1)[1])*.18));
     ctx.save();ctx.translate((x+(u-x)*half-center[0])*scale,(center[1]-y-(v-y)*half)*scale);
     ctx.rotate(Math.atan2(sign*(y-v),sign*(u-x)));
     ctx.beginPath();ctx.moveTo(size,0);ctx.lineTo(-size,-size*.8);ctx.lineTo(-size,size*.8);ctx.closePath();
     ctx.strokeStyle='#122a36';ctx.lineWidth=1.5;ctx.stroke();ctx.fillStyle='#ff91af';ctx.fill();ctx.restore();
   }
 }
 ctx.fillStyle='#e4fff4';
 for(const road of drawing.roads)for(const [x,y] of [road[0],road.at(-1)]){
   ctx.beginPath();ctx.arc((x-center[0])*scale,(center[1]-y)*scale,weight*.74,0,7);ctx.fill();
 }
 ctx.globalAlpha=1;
 for(const [i,[x,y]] of (drawing.stats?.centers||[]).entries()){
   if(drawing.stats.regions){
     const u=(x-center[0])*scale,v=(center[1]-y)*scale;
     ctx.beginPath();ctx.arc(u,v,12,0,7);ctx.fillStyle=i===selected?localColors[i]:'#102936';ctx.fill();
     ctx.strokeStyle=localColors[i];ctx.lineWidth=2;ctx.stroke();
     ctx.font='bold 13px Arial';ctx.textAlign='center';ctx.fillStyle=i===selected?'#102936':'white';ctx.fillText(letter(i),u,v+4);
     continue;
   }
   ctx.beginPath();ctx.arc((x-center[0])*scale,(center[1]-y)*scale,7,0,7);
   ctx.fillStyle='#fcffff';ctx.fill();ctx.strokeStyle='#109d93';ctx.lineWidth=4;ctx.stroke();
 }
 if(!flow.hidden)startFlow(drawing.roads,paths,scale,weight,$('pattern').value);
 const length=[1,2,5,10,20,50,100,200,500,1000,2000,5000].filter(n=>n*scale<130).pop()||1;
 $('scale').style.width=length*scale+'px';set('scale',length>=1000?length/1000+' km':length+' m');
}
function magnify(factor){zoom=Math.max(.6,Math.min(10,zoom*factor));paint()}
$('plus').onclick=()=>magnify(1.3);$('minus').onclick=()=>magnify(1/1.3);$('reset').onclick=reset;
canvas.onwheel=e=>{e.preventDefault();magnify(e.deltaY>0?.88:1.14)};
canvas.onpointerdown=e=>{drag=[e.clientX-dx,e.clientY-dy];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(drag){dx=e.clientX-drag[0];dy=e.clientY-drag[1];paint()}};
canvas.onlostpointercapture=()=>drag=null;
window.onresize=paint;
let version=0, previewTimer,valid=false;
function indicators(){
 for(const [id] of knobs)set(id+'Out',$(id).value);
 $('metro').hidden=!metro();
 $('spatial').hidden=$('graphSize').hidden=!spatial();
 $('cityPick').hidden=!fromCity();
 $('mix').hidden=fromCity();

}
function design(){
 if(metro())return metroDesign();
 return {generator:'spatial',seed:+$('seed').value,km:+$('km').value,nodes:+$('nodes').value,
         reference:fromCity()?$('reference').value:'',...Object.fromEntries(knobs.map(([id])=>[id,+$(id).value]))};
}
function preview(){
 clearTimeout(previewTimer);
 const revision=++version;
 indicators();
 valid=mode!=='new';
 $('run').disabled=!online||!valid;
 $('progress').hidden=true;
 if(mode==='new'){
   if(metro())regionEditor();
   result={};
   if(!drawing?.directions)map(null,0,layoutName());
   set('status','Building preview…');
   request('/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...design(),pattern:$('pattern').value.toLowerCase(),level:+$('level').value})})
    .then(d=>{if(revision===version){
      map(d,d.area,layoutName());
      valid=true;$('run').disabled=!online;
      set('status','Preview · '+(Math.round(50*+$('km').value)*(+$('level').value===4?16:1)).toLocaleString()+' requested trips');
    }}).catch(e=>{if(revision===version){map(null,0,'Unavailable layout');set('status',e.message)}});
 }else{
   const c=maps[$('network').value];
   if(!c){
     valid=false;$('run').disabled=true;result={};render();map(null,0,'No matches');
     set('status','Clear the search to see more maps.');return;
   }
   preferred=c.key;
   $('level').querySelector('[value="4"]').disabled=!online&&!c.runs[4];
   if(!online&&!c.runs[$('level').value])$('level').value='0';
   $('pattern').value=c.pattern[0].toUpperCase()+c.pattern.slice(1);
   map(c,c.area,c.title);
   const saved=c.runs[$('level').value];
   result=saved?{...saved,recorded:true}:{};
   set('status',saved?'':'No recorded run at this demand. Run live to compare.');
 }
 render();
}
function busy(flag){
 for(const el of document.querySelectorAll('#metro button,#metro input,#metro select,#count'))el.disabled=flag;
 for(const b of menus)b.disabled=flag||(!online && b.dataset.mode==='new');
 for(const id of [...settings,'random','mix','search','source'])$(id).disabled=flag;
 $('pattern').disabled=flag||mode!=='new';
 $('run').disabled=flag||!online||!valid;
 $('run').innerHTML=flag?'Evaluating…':!online?'Offline · recorded results only':mode==='new'?'Generate and evaluate <span>↗</span>':'Run live comparison <span>↗</span>';
}
function select(m){
 mode=m;menus.forEach(b=>b.classList.toggle('active',b.dataset.mode===m));
 $('selectmap').hidden=m==='new';$('generate').hidden=m!=='new';
 if(m!=='new'){
   fillMaps();
 }else $('pattern').value='Distributed';
 busy(false);preview();
}
menus.forEach(b=>b.onclick=()=>select(b.dataset.mode));
for(const id of settings)$(id).onchange=preview;
function graphPreset(){
 const p=profiles[$('reference').value];
 const values=fromCity()?[Math.min(4,Math.max(2,p.degree)),1,85,0,0,Math.round(100*p.alignment),85,Math.min(100,Math.round(400*p.hist[0])),3]:presets[$('preset').selectedIndex];
 knobs.forEach(([id],i)=>$(id).value=values[i]);preview();
}
$('preset').onchange=$('reference').onchange=graphPreset;
$('mix').onclick=()=>{
 $('preset').selectedIndex=($('preset').selectedIndex+1+Math.floor(Math.random()*3))%4;
 $('nodes').value=75+Math.floor(Math.random()*220);
 $('seed').value=Math.floor(Math.random()*1000000);
 graphPreset();
};
for(const [id] of knobs)$(id).oninput=()=>{
 version++;valid=false;$('run').disabled=true;indicators();
 result={};render();set('status','Updating preview…');
 clearTimeout(previewTimer);previewTimer=setTimeout(preview,150);
};
$('arm').onchange=render;
$('random').onclick=()=>{$('seed').value=Math.floor(Math.random()*1000000);preview()};
async function request(path,opts){
 const r=await fetch(path,opts);const data=await r.json();
 if(!r.ok)throw Error(data.error||'Server unavailable');return data;
}
$('run').onclick=async()=>{
 if(mode==='new' && (metro()?['seed']:['seed','nodes']).some(id=>!$(id).reportValidity()))return;
 if(mode==='new' && metro()){$('editor').hidden=true;regionEditor()}
 version++;
 const spec={key:mode==='new'?'new':$('network').value,level:+$('level').value,pattern:$('pattern').value.toLowerCase(),...design()};
 busy(true);result={};render();set('status','Starting live evaluation…');
 const start=performance.now(),bar=$('progress');bar.hidden=false;bar.removeAttribute('value');
 try{
   const job=await request('/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(spec)});
   let mapped=mode!=='new';
   for(;;){
     const s=await request('/status');
     if(s.id!==job.id)throw Error('This run was replaced. Please retry.');
     if(s.error)throw Error(s.error);
     if(!mapped && s.area){map(await request('/shape'),s.area,layoutName());mapped=true}
     result=s;render();
     let note=s.stage+' · '+((performance.now()-start)/1000).toFixed(1)+' s elapsed';
     if(s.progress){
       const [now,end]=s.progress;bar.max=end;bar.value=now;
       note+=' · '+now+' / '+end+' sim seconds';
     }
     if(s.done){set('status','');break}
     set('status',note);await new Promise(r=>setTimeout(r,240));
   }
 }catch(e){set('status','Live run unavailable. '+e.message)}
 finally{bar.hidden=true;busy(false)}
};
window.addEventListener('DOMContentLoaded',()=>select('crop'));
if(live)Promise.all([request('/status'),request('/profiles.json')]).then(([,data])=>{
 Object.assign(profiles,data);
 $('reference').replaceChildren(...Object.entries(data).map(([id,p])=>new Option(p.name,id)));
 $('reference').value='aachen__germany';
 $('localCity').replaceChildren(...Object.entries(data).map(([id,p])=>new Option(p.name,id)));
 online=true;set('health','●  Local');busy(false);
}).catch(()=>{});


let chartModel='N';
for(const [id,name] of Object.entries(models)){
 const button=document.createElement('button');
 button.textContent=name;
 button.dataset.model=id;
 button.onclick=()=>{chartModel=id;drawErrors()};
 $('modelTabs').append(button);
}
function drawErrors(){
 const key=$('arm').value+'-'+chartModel;
 const level=$('level').value;
 const {errors,mae}=benchmark[level];
 const values=errors[key];
 const actual=result.ref.service,pred=result.pred[key][0],gap=Math.abs(pred-actual);
 for(const b of $('modelTabs').children)b.setAttribute('aria-pressed',b.dataset.model===chartModel);
 set('currentError',gap===0?'Exact match with SUMO':(gap<.005?'<0.01':fmt(gap))+' points '+(pred>actual?'above':'below')+' SUMO');
 const smaller=values.filter(x=>x<gap).length;
 $('hist').setAttribute('aria-label',smaller+' of '+values.length+' validation maps had a smaller error.');
 const bins=Array(11).fill(0);
 const bin=x=>Math.min(10,Math.floor(x));
 for(const x of values)bins[bin(x)]++;
 const max=Math.max(...bins);
 $('hist').replaceChildren(...bins.map((n,i)=>{
   const col=document.createElement('div');
   const label=i===10?'10+':i+'–'+(i+1);
   col.classList.toggle('highlight',i===bin(gap));
   col.title=(i===bin(gap)?$('hist').getAttribute('aria-label')+' ':'')+n+' maps with '+(i===10?'at least 10':i+' to under '+(i+1))+' points of error';
   col.setAttribute('aria-label',col.title);
   col.innerHTML='<strong>'+n+'</strong><i style="height:'+n*76/max+'px"></i><span>'+label+'</span>';
   return col;
 }));
 set('means',models[chartModel]+' '+fmt(mae[key])+' pts   ·   Routing alone '+fmt(mae.routing)+' pts');
}
function showExample(key,level){
 preferred=key;
 $('search').value='';
 $('source').value='all';
 $('level').value=level;
 $('arm').value='mixed';
 select('crop');
 window.scrollTo(0,0);
}
$('closeCase').onclick=()=>showExample('jakarta__indonesia','0');
$('missCase').onclick=()=>showExample('tunis__tunisia-1-2','4');
