'use strict';
const $=id=>document.getElementById(id), canvas=$('canvas'), ctx=canvas.getContext('2d');
const live=location.protocol==='http:' && ['127.0.0.1','localhost'].includes(location.hostname);
const models={N:'ANN',G:'GNN',C:'CNN',T:'CatBoost'};
const menus=[...document.querySelectorAll('nav button')];
const grown=live && location.hash!=='#classic';
const properties=[
 ['amount','Street density',20,'density','Road budget','Total street length per square kilometer.'],
 ['smooth','Smoothness',60,'smooth','Bend reduction','How strongly streets resist unnecessary bends.'],
 ['links','Connectivity',70,'link','Optional links','How readily streets join when a connection is feasible.'],
 ['angles','Right angles',75,'angle','Right-angle bias','How closely branches follow a right angle.'],
 ['parent','Branch preference',72.5,'parent','Branch reuse','Higher values favor streets that already have branches.'],
 ['hierarchy','Street hierarchy',65,'hierarchy','Length contrast','How much farther higher-ranked streets can grow.'],
 ['orientation','Local alignment',48,'orientation','Local alignment','Higher values favor nearby streets over the citywide axis.'],
 ['oneWay','One-way streets',12,'oneWay','One-way bias','How often one-way roads are proposed. Arrows show accepted directions.']
];
const categories=[
 ['City structure',['amount','links','parent','hierarchy']],
 ['Street geometry',['angles','smooth']],
 ['Travel direction',['oneWay']],
 ['Experimental',['orientation']]
];
const extras=new Set(['orientation']);
const groups=new Map(properties.map(([key,,level,prefix])=>[key,key==='amount'?
 [['amount',level],['concentration',65],['densityShape',50],['patch',45],['densitySkew',50]]:
 [[key,level],[prefix+'Spread',0],[prefix+'Shape',50],[prefix+'Scale',45],...(['angles','parent'].includes(key)?[[prefix+'Skew',50]]:[])]]));
const retired=new Set(['linkShape','forkShape','oneWayShape','oneWaySpread','oneWayScale','forkSpread','forkScale']);
const families=Object.fromEntries([...groups].filter(([,rows])=>!retired.has(rows[2][0]))
 .map(([key,rows])=>[key,rows[2][0].replace(/Shape$/,'Family')]));
const familyValues=Object.fromEntries(Object.values(families).map(id=>[id,0]));
const stops=['Custom','Uniform','Normal','Exponential','Power law'];
const stopHelp=['Use your saved tail and skew settings','Equal frequency across the interval','Bell curve truncated at three standard deviations','Exponential decay over five scale lengths','Bounded inverse square, exponent 2'];
const advanced=new Set(['angleSkew','parentSkew','angleShape','smoothShape','linkScale','parentShape',
 'hierarchySpread','hierarchyShape','hierarchyScale','orientation','orientationSpread',
 'orientationShape','orientationScale']);
const knobs=grown?[...groups.values()].flat().map(([id])=>id).filter(id=>!retired.has(id)):['rings','connectivity','direction'];
const numeric=grown?['seed',...knobs]:['seed','km','centers','bridges','density',...knobs];
const c1Sliders=['side','crossings','redundancy','oneWayRate'];
const legacy=()=>grown&&$('generator').value==='c1';
const settings=['network','level','pattern',...numeric,...(grown?['generator','family','c1Width',...c1Sliders]:[])];
let fieldVersion=0,queuedField=null,fetchingField=false,fieldKey='',locked=false;
async function refreshFields(){
 if(fetchingField)return;
 fetchingField=true;
 try{
   while(queuedField){
     const next=queuedField;queuedField=null;
     await next();
     if(queuedField)await new Promise(done=>setTimeout(done,24));
   }
 }finally{fetchingField=false}
}
if(grown){
 const [base,other,seedRow]=$('generate').querySelectorAll('.cols');
 base.remove();other.remove();
 seedRow.insertAdjacentHTML('afterbegin','<label>Generator<select id="generator"><option value="grown">Street growth</option><option value="c1">Legacy C1</option></select></label>');
 seedRow.insertAdjacentHTML('afterend',`<div id="propertyRow" class="cols"></div>
 <div id="legacyEditor" hidden>
 <div class="cols"><label>Layout<select id="family">${['Grid','Organic','Hierarchy','Mixed','Radial'].map(n=>`<option value="${n.toLowerCase()}">${n}</option>`).join('')}</select></label>
 <label>Map width<select id="c1Width"><option value="1">1 km</option><option value="2.5" selected>2.5 km</option><option value="4">4 km</option><option value="5">5 km</option></select></label></div>
 <div class="controls">${c1Sliders.map((id,i)=>`<div class="control"><label id="${id}Label" for="${id}">${['Nodes per side','Crossings','Extra links','One-way streets'][i]}</label><output id="${id}Out" for="${id}"></output><input type="range" id="${id}" min="${[5,1,0,0][i]}" max="${[25,12,100,100][i]}" value="${[12,6,80,2][i]}"></div>`).join('')}</div>
 <div id="cutHint"></div></div>`);
 $('tune').hidden=true;
 const options=categories.map(([label,keys])=>`<optgroup label="${label}">${keys.map(key=>
   `<option value="${key}">${properties.find(row=>row[0]===key)[1]}</option>`).join('')}</optgroup>`).join('');
 $('propertyRow').insertAdjacentHTML('afterbegin',`<label><span id="category">Street property</span><select aria-label="Street property" id="property">${options}</select></label>`);
 const panel=$('tuning');
 $('propertyRow').insertAdjacentHTML('beforeend','<button id="advanced" type="button" aria-pressed="false" aria-controls="tuning property" title="Show experimental properties and more sliders">Advanced</button>');
 let primary='amount';
 $('advanced').onclick=()=>{
   const on=$('advanced').getAttribute('aria-pressed')!=='true';
   $('advanced').setAttribute('aria-pressed',String(on));
   if(!on&&extras.has($('property').value))$('property').value=primary;
   indicators();
 };
 panel.hidden=false;
 panel.className='editor';
 panel.innerHTML=properties.map(([key,name,,,main,hint])=>{
   const labels=[main,key==='amount'?'Concentration':'Local variation','Tail weight','Patch size','Skewness'];
   return `<div class="controls" data-group="${key}" hidden>${groups.get(key).map(([id,value],i)=>
     retired.has(id)?'':`<div class="control" data-tier="${advanced.has(id)?'advanced':'primary'}"><label for="${id}" title="${[hint,'How much the value changes across the map.','Higher settings give extreme values more weight at the same mean, variation and skewness.','How far similar settings extend across the map.','Move left for a longer low tail or right for a longer high tail, within the feasible range.'][i]}">${labels[i]}</label><output id="${id}Out" for="${id}"></output>
      <input id="${id}" type="range" aria-label="${name} · ${labels[i]}" min="0" max="100" step="${i===0 ? 0.5 : i===2||i===4 ? 0.1 : 1}" value="${value}"></div>`).join('')}</div>`;
 }).join('')+`<div id="morphBox" hidden>
 <label for="morph" title="Blend corresponding percentiles. The available spread depends on the shape.">Distribution</label><output id="morphOut" for="morph"></output>
 <input id="morph" type="range" min="0" max="100" step="0.1" value="0">
 <div id="stops">${stops.map((label,i)=>`<button type="button" data-stop="${25*i}" title="${stopHelp[i]}">${label}</button>`).join('')}</div>
 </div><div class="distribution">
 <div class="histogram"><div class="limits"><span id="low"></span><strong>Input distribution</strong><span id="high"></span></div>
 <svg id="profile" viewBox="0 0 216 34" preserveAspectRatio="none" role="img" aria-label="Distribution of local input values"></svg></div>
 <canvas id="patches" width="64" height="64" role="img" aria-label="Spatial pattern, darker means higher" title="Darker areas have higher input values"></canvas>
 <button id="resetProperty" type="button" title="Restore all settings for this property">Reset <br>property</button></div>
 <div id="fieldHint" hidden></div>
`;
 $('morph').oninput=()=>{
   familyValues[families[$('property').value]]=+$('morph').value;
   schedulePreview('morph');
 };
 $('morph').onchange=preview;
 for(const button of $('stops').children)button.onclick=()=>{
   const id=families[$('property').value];
   if(familyValues[id]===+button.dataset.stop)return;
   familyValues[id]=+button.dataset.stop;
   preview();
 };
 $('property').onchange=()=>{
   if(!extras.has($('property').value))primary=$('property').value;
   indicators();
 };
 $('resetProperty').onclick=()=>{
   const family=families[$('property').value];
   if(family)familyValues[family]=0;
   for(const [id,value] of groups.get($('property').value))if(!retired.has(id))$(id).value=value;
   preview();
 };
}else settings.push('terrain','streets');

function updateMorph(position,disabled){
 const index=Math.floor(position/25);
 const percent=+(4*(position-index*25)).toFixed(1);
 const label=percent?`${stops[index]} → ${stops[index+1]} · ${percent}%`:stops[index];
 $('morph').value=position;
 $('morph').disabled=disabled;
 $('morph').setAttribute('aria-valuetext',label);
 set('morphOut',label);
 for(const button of $('stops').children){
   button.setAttribute('aria-pressed',String(position===+button.dataset.stop));
   button.disabled=disabled;
 }
}

function updateEditor(){
 const c1=legacy();
 $('propertyRow').hidden=$('tuning').hidden=c1;
 $('legacyEditor').hidden=!c1;
 if(c1){
   const radial=$('family').value==='radial';
   $('crossings').max=$('side').value;
   set('sideLabel',radial?'Rings':'Nodes per side');
   set('cutHint',radial?'Gold links connect the inner and outer rings. Each ring has '+$('side').value+' nodes.':'Gold links connect the left and right halves.');
   for(const id of c1Sliders)set(id+'Out',$(id).value+(['redundancy','oneWayRate'].includes(id)?'%':''));
   return;
 }
 const key=$('property').value;
 const density=key==='amount';
 const ids=groups.get(key).map(([id])=>id);
 const [level,spread,shape,scale,skew]=groups.get(key).map(([id,v])=>retired.has(id)?v:+$(id).value);
 const family=familyValues[families[key]]??0;
 const showAll=$('advanced').getAttribute('aria-pressed')==='true';
 $('advanced').disabled=locked;
 for(const id of extras){
   const option=$('property').querySelector('[value="'+id+'"]');
   option.parentElement.hidden=option.disabled=option.hidden=!showAll;
 }
 set('category',$('property').selectedOptions[0].parentElement.label);
 for(const control of document.querySelectorAll('[data-tier="advanced"]'))control.hidden=!showAll;
 const active=document.querySelector('[data-group="'+key+'"]');
 const canVary=!retired.has(ids[1])&&(showAll||!advanced.has(ids[1]));
 const hasShape=!!families[key]&&canVary;
 const hasScale=!retired.has(ids[3])&&(showAll||!advanced.has(ids[3]));
 const fixed=!density&&(level===0||level===100);
 const flat=fixed||!spread;
 $('morphBox').hidden=!hasShape;
 if(hasShape){
   const row=$(ids[1]).closest('.control');
   if(row.nextElementSibling!==$('morphBox'))row.after($('morphBox'));
   updateMorph(family,locked||flat);
 }
 for(const id of [ids[2],ids[4]])if(id&&!retired.has(id)){
   $(id).closest('.control').hidden=family>0||(advanced.has(id)&&!showAll);
 }
 const visible=active.querySelectorAll('.control:not([hidden])');
 for(const control of visible)control.classList.toggle('wide',visible.length%2===1&&control===visible[visible.length-1]);
 const modified=[...advanced].some(id=>$(id).value!==$(id).defaultValue);
 $('advanced').classList.toggle('modified',modified&&!showAll);
 $('advanced').title=modified&&!showAll?'Advanced settings active · Show controls':'Show experimental properties and more sliders';
 for(const panel of document.querySelectorAll('[data-group]'))panel.hidden=panel.dataset.group!==key;
 for(const [i,id] of ids.entries()){
   if(retired.has(id))continue;
   const item=$(id);
   item.disabled=locked||(i===1&&fixed)||(i>=2&&flat);
   item.closest('.control').classList.toggle('inactive',item.disabled&&!locked);
   let value=item.value;
   if(i===0&&density)value=(5+.17*level).toFixed(1)+' km/km²';
   if(i===2)value=(shape<35?'Lighter':shape>65?'Heavier':'Mid')+' · '+shape;
   if(i===4)value=(skew<50?'← ':skew>50?'→ ':'')+skew;
   if(i===3)value=(scale<33?'Small':scale>67?'Large':'Medium')+' · '+scale;
   set(id+'Out',value);
   item.setAttribute('aria-valuetext',value);
 }
 $('resetProperty').disabled=locked||(!family&&groups.get(key).every(([id,v])=>retired.has(id)||+$(id).value===v));
 $('property').disabled=locked;
 $('profile').parentElement.hidden=$('patches').hidden=retired.has(ids[1]);
 $('resetProperty').parentElement.classList.toggle('simple',retired.has(ids[1]));
 $('fieldHint').hidden=!flat||!canVary||(!fixed&&!hasShape&&!hasScale);
 set('fieldHint',fixed?'Move the first slider away from its limit to vary this property.':
     'Increase '+(density?'concentration':'local variation')+' to adjust '+(hasShape&&hasScale?'the distribution and patch size':hasShape?'the distribution':'patch size')+'.');
 const spec={...design(),property:key};
 const signature=JSON.stringify([key,spec.seed,level,spread,shape,scale,skew,family,hasShape]);
 if(fieldKey===signature)return;
 fieldKey=signature;
 queuedField=null;
 const revision=++fieldVersion;
 if(retired.has(ids[1]))return;
 $('profile').parentElement.classList.add('pending');
 $('patches').classList.add('pending');
 const patch=$('patches').getContext('2d');
 if(!$('seed').checkValidity()){
   $('profile').replaceChildren();patch.clearRect(0,0,64,64);
   return;
 }
 queuedField=async()=>{
   try{
     const {bins,pixels,skewness,kurtosis,low,high}=await request('/distribution',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(spec)});
     if(revision!==fieldVersion||$('property').value!==key||!$('seed').checkValidity())return;
     const axis=v=>density?+v.toFixed(2)+'×':String(Math.round(v*100));
     set('low',axis(low));set('high',axis(high));
     const showMoments=!flat&&hasShape&&skewness!=null;
     const caption=$('profile').previousElementSibling.querySelector('strong');
     caption.textContent=showMoments?'Skew '+skewness.toFixed(2)+' · Kurtosis '+kurtosis.toFixed(2):'Input distribution';
     caption.title=showMoments?'Measured across the input grid. Positive skew means a longer high tail. Kurtosis measures the weight of extreme deviations.':'Frequency of local settings across the map';
     const peak=Math.max(...bins);
     $('profile').innerHTML=bins.map((n,i)=>{
       const h=n?Math.max(1,33*n/peak):0;
       return `<rect x="${216*i/bins.length}" width="${216/bins.length-.6}" y="${34-h}" height="${h}" rx="1"><title>${(100*n/4096).toFixed(1)}% of cells</title></rect>`;
     }).join('');
     const image=patch.createImageData(64,64);
     pixels.forEach((v,i)=>{
       const t=density?Math.sqrt(v/255):v/255;
       image.data.set([240-237*t,248-159*t,245-169*t,255],4*i);
     });
     patch.putImageData(image,0,0);
     if(revision!==fieldVersion)return;
     $('profile').parentElement.classList.remove('pending');
     $('patches').classList.remove('pending');
   }catch{
     if(revision===fieldVersion){$('profile').replaceChildren();patch.clearRect(0,0,64,64);fieldKey='';$('fieldHint').hidden=false;set('fieldHint','Distribution preview unavailable.')}
   }
 };
 refreshFields();
}
const layoutName=()=>legacy()?'C1 · '+$('family').selectedOptions[0].text+' · '+$('c1Width').value+' km':grown?'Generated · 2.5 km':$('terrain').value+' · '+$('streets').value.toLowerCase()+' streets';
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
 $('rows').innerHTML=data.map(([name,s,c,err])=>'<tr class="'+(name==='SUMO'?'ref':'')+'"><td>'+name+'</td><td>'+fmt(s)+'</td><td>'+fmt(c)+(c!=null?'%':'')+'</td><td class="'+(err===best?'best':'')+'">'+(err>0&&err<.005?'&lt;0.01':fmt(err))+'</td></tr>').join('');
 $('runInfo').hidden=!ref;
 if(ref)set('runSummary',(result.recorded?'Recorded':'Live')+' · '+(ref.counts.arrived||0).toLocaleString()+' of '+ref.offered.toLocaleString()+' trips completed');
 const failures=Object.entries(ref?.counts||{}).filter(([name,n])=>name!=='arrived' && n>0);
 set('accounting',failures.map(([name,n])=>n.toLocaleString()+' '+({no_path:'no route',unsnappable:'outside road access',unfinished:'unfinished'}[name]||name.replaceAll('_',' '))).join(' · '));

}
function reset(){
 zoom=1;dx=dy=0;paint();
}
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
 Inbound:{ms:4900,travel:.78,color:[255,152,42]},
 Cross:{ms:6200,travel:.86,color:[167,104,255]},
 Local:{ms:3000,travel:.60,color:[20,228,143]},
 Distributed:{ms:4500,travel:.72,color:[0,171,255]}
};
function startFlow(roads,paths,scale,weight,pattern){
 const style=styles[pattern];
 flow.dataset.pattern=pattern;
 flowToggle.title=pattern+' · '+({Inbound:'Toward dense districts',Local:'Within neighborhoods',Cross:'Across districts',Distributed:'Around the city'}[pattern])+' · Illustration only';
 flow.width=canvas.width;flow.height=canvas.height;
 const matrix=ctx.getTransform(),ratio=devicePixelRatio||1;
 ink.setTransform(matrix);
 ink.lineWidth=weight;ink.lineCap='round';ink.lineJoin='round';
 // Stagger departures over multiple waves, keeping the whole journey
 // together even when its tail crosses the cycle boundary.
 const waves=Math.max(1,Math.ceil(paths.length/64)), resolution=160;
 const bins=Array.from({length:resolution*waves},()=>new Path2D());
 // Move continuously through each junction. A gap at the end lets the tail fade
 // before the next pulse starts. Time is decorative, not simulated travel time.
 paths.forEach((path,i)=>{
   const segments=[];
   const length=traceRoads(roads,path,(...s)=>segments.push(s));
   if(!length)return;
   const offset=i*waves/paths.length;
   // Longer trips take more time. Cap slow detours to keep the map legible.
   const duration=style.travel*Math.min(1.45,Math.max(.35,
     Math.sqrt(length/(Math.max(...extent)*({Local:.27,Cross:1.1,Distributed:.65,Inbound:.65}[pattern])))));
   for(const [x,y,u,v,dist,len] of segments){
     const a=(x-center[0])*scale,b=(center[1]-y)*scale;
     const sx=(u-x)*scale,sy=(y-v)*scale;
     const n=Math.ceil(len/length*duration*resolution);
     for(let k=0;k<n;k++){
       const phase=offset+duration*(dist+len*(k+.5)/n)/length;
       const bin=bins[Math.floor(phase*resolution)%bins.length];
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
   const phase=(time/style.ms%waves)*resolution;
   // Paint tails before crests on shared links.
   for(let step=32;step>=0;step--){
     const i=(Math.floor(phase)-step+bins.length)%bins.length;
     const t=(step+phase%1)/33;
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
 drawOverlay();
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
 if(drawing.stats?.water?.length){
   ctx.beginPath();
   drawing.stats.water.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo'](x*scale,-y*scale));
   ctx.fillStyle='#185675';ctx.fill();
 }
 ctx.beginPath();
 for(const road of drawing.roads){
   road.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo']((x-center[0])*scale,(center[1]-y)*scale));
 }
 const weight=Math.min(5,Math.max(1.3,52/Math.sqrt(drawing.roads.length))*Math.sqrt(zoom));
 ctx.strokeStyle='#07303a';ctx.lineWidth=weight+2;ctx.stroke();
 ctx.strokeStyle=drawing.stats?.primary?'#6fb8b2':'#87d9cb';ctx.lineWidth=weight;ctx.stroke();
 if(drawing.stats?.primary){
   ctx.beginPath();
   for(const i of drawing.stats.primary)drawing.roads[i].forEach(([x,y],j)=>
     ctx[j?'lineTo':'moveTo'](x*scale,-y*scale));
   ctx.strokeStyle='#b7f3d9';ctx.lineWidth=weight*1.5;ctx.stroke();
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
 if(!drawing.stats?.primary)
 for(const road of drawing.roads)for(const [x,y] of [road[0],road.at(-1)]){
   ctx.beginPath();ctx.arc((x-center[0])*scale,(center[1]-y)*scale,weight*.74,0,7);ctx.fill();
 }
 ctx.globalAlpha=1;
 for(const [x,y] of drawing.stats?.centers||[]){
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
 if(grown){if(mode==='new')updateEditor();return}
 for(const id of knobs)set(id+'Out',$(id).value+(id==='direction'?'%':''));
 $('bridgeField').hidden=$('terrain').value!=='River';
}
function design(){
 if(legacy())return {generator:'c1',family:$('family').value,km:+$('c1Width').value,seed:+$('seed').value,
   side:+$('side').value,crossings:+$('crossings').value,redundancy:+$('redundancy').value/100,one_way:+$('oneWayRate').value/100};
 if(grown)return {generator:'grown',...familyValues,...Object.fromEntries(numeric.map(id=>[id,+$(id).value]))};
 return {generator:'city',terrain:$('terrain').value,streets:$('streets').value,
         ...Object.fromEntries(numeric.map(id=>[id,+$(id).value]))};
}
// Preview-only layer. Neither the ghost roads nor change marks enter scoring.
const overlay=document.createElement('canvas');
overlay.id='edits';overlay.hidden=true;
overlay.setAttribute('aria-hidden','true');
flow.after(overlay);
const pen=overlay.getContext('2d');
let stage=null,changes=null,clearEdits,previousDesign=null;
function clearOverlay(){
 clearTimeout(clearEdits);
 stage=changes=null;
 overlay.hidden=true;
 overlay.className='';
 canvas.classList.remove('ghost');
 flow.classList.remove('paused');
}
function drawOverlay(){
 if(!stage&&!changes)return;
 overlay.hidden=false;
 overlay.width=canvas.width;overlay.height=canvas.height;
 const r=devicePixelRatio||1;
 const scale=zoom*Math.min(.84*canvas.clientWidth,Math.max(100,canvas.clientHeight-226))/2500;
 pen.setTransform(r*scale,0,0,-r*scale,r*(canvas.clientWidth/2+dx),r*(canvas.clientHeight/2+33+dy));
 pen.lineJoin=pen.lineCap='round';
 function trace(roads,color,width){
   pen.beginPath();
   for(const road of roads)road.forEach(([x,y],j)=>pen[j?'lineTo':'moveTo'](x,y));
   pen.strokeStyle=color;pen.lineWidth=width/scale;pen.stroke();
 }
 if(stage){
   trace(stage,'#66e2d028',5);
   trace(stage,'#a0ecdcbd',1.6);
 }else{
   const faint=changes.broad;
   trace(changes.removed,faint?'#f0a49530':'#f0a49591',2);
   trace(changes.added,faint?'#ffda8966':'#ffda89eb',faint?2:3.5);
 }
}
// Compare short pieces spatially. Road IDs change after splitting or reordering.
// Sign follows the tangent so a reversed polyline with reversed sign still matches.
function pieces(data){
 const grid=new Map(),list=[];
 data.roads.forEach((road,i)=>{
   const sign=data.directions[i]||0;
   for(let j=1;j<road.length;j++){
     const [x,y]=road[j-1],[a,b]=road[j],u=a-x,v=b-y,len=Math.hypot(u,v);
     if(!len)continue;
     const n=Math.ceil(len/6);
     for(let k=0;k<n;k++){
       const p=[x+u*k/n,y+v*k/n],q=[x+u*(k+1)/n,y+v*(k+1)/n];
       const m=(p[0]+q[0])/2,h=(p[1]+q[1])/2;
       const cell=Math.floor(m/12)*1000+Math.floor(h/12);
       const part={p,q,m,h,cell,sign,ux:u/len,uy:v/len,length:len/n};
       if(!grid.has(cell))grid.set(cell,[]);
       grid.get(cell).push(part);list.push(part);
     }
   }
 });
 return {grid,list};
}
function differs(part,grid){
 for(const offset of [-1000,0,1000])for(let j=-1;j<=1;j++){
   const near=grid.get(part.cell+offset+j);
   if(!near)continue;
   for(const s of near){
     const dot=s.ux*part.ux+s.uy*part.uy;
     if(Math.abs(dot)<.994||s.sign!==part.sign*Math.sign(dot))continue;
     const x=part.m-s.p[0],y=part.h-s.p[1];
     const t=Math.max(0,Math.min(s.length,x*s.ux+y*s.uy));
     if((x-s.ux*t)**2+(y-s.uy*t)**2<.45**2)return false;
   }
 }
 return true;
}
function highlight(old,data){
 const before=pieces(old),after=pieces(data);
 const delta=(a,b)=>a.list.filter(p=>differs(p,b.grid)).map(p=>[p.p,p.q]);
 const added=delta(after,before),removed=delta(before,after);
 if(!added.length&&!removed.length)return;
 changes={added,removed,broad:added.length+removed.length>.35*(before.list.length+after.list.length)};
 drawOverlay();
 overlay.className='highlight';
 clearEdits=setTimeout(clearOverlay,2400);
}

function loading(label){
 $('run').setAttribute('aria-busy',String(!!label));
 $('run').innerHTML=label?label+'<span class="spinner" aria-hidden="true"></span>':
    !online&&live?'Connecting…':!online?'Offline · recorded results only':mode==='new'?'Generate and evaluate <span>↗</span>':'Run live comparison <span>↗</span>';
}
function post(path,spec){
 return request(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(spec)});
}
async function buildPreview(revision){
 const designNow=design();
 const spec={...designNow,pattern:$('pattern').value.toLowerCase(),level:+$('level').value};
 const last=previousDesign;
 const old=grown&&last?.generator===designNow.generator&&drawing?.directions?drawing:null;
 const edits=Object.keys(designNow).filter(k=>designNow[k]!==last?.[k]);
 const rebuild=designNow.generator==='grown'&&(!old||edits.some(k=>!/^(smooth|link|oneWay)/.test(k)));
 const compare=old&&edits.length&&designNow.seed===last.seed&&designNow.family===last.family&&designNow.km===last.km;
 const opts=compare?[zoom,dx,dy]:null;
 loading(edits.length?'Generating…':'Preparing trips…');
 if(old&&edits.length){
   canvas.classList.add('ghost');flow.classList.add('paused');
 }
 try{
   let replay;
   if(rebuild&&!still.matches){
     const stages=await post('/growth',designNow);
     if(revision!==version)return;
     loading('Drawing streets…');
     set('status','Growth replay');
     replay=(async()=>{
       for(const roads of stages){
         if(revision!==version||still.matches)return;
         stage=roads;drawOverlay();
         await new Promise(done=>setTimeout(done,125));
       }
     })();
   }
   const [data]=await Promise.all([post('/preview',spec),replay]);
   if(revision!==version)return;
   clearOverlay();
   map(data,data.area,layoutName());
   if(opts){[zoom,dx,dy]=opts;paint()}
   previousDesign=designNow;
   const same=compare&&JSON.stringify([old.roads,old.directions])===JSON.stringify([data.roads,data.directions]);
   if(compare&&!same)highlight(old,data);
   valid=true;$('run').disabled=!online;
   const trips=Math.round(50*(designNow.km??2.5))*(spec.level===4?16:1);
   set('status','Preview · '+(same?'Streets unchanged · ':'')+trips.toLocaleString()+' requested trips');
 }catch(e){
   if(revision!==version)return;
   version++;clearOverlay();previousDesign=null;loading('');
   map(null,0,'Unavailable layout');set('status',e.message);
   reconnectIfNeeded(e);
 }finally{
   if(revision===version)loading('');
 }
}

function preview(){
 clearOverlay();loading('');
 clearTimeout(previewTimer);
 const revision=++version;
 indicators();
 valid=mode!=='new';
 $('run').disabled=!online||!valid;
 $('progress').hidden=true;
 if(mode==='new'){
   if(!$('seed').checkValidity()){
     result={};render();map(null,0,layoutName());set('status','Choose a seed from 0 to 999999.');return;
   }
   result={};
   if(!drawing?.directions)map(null,0,layoutName());
   set('status','Building preview…');
   buildPreview(revision);
 }else{
   previousDesign=null;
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
 for(const b of menus)b.disabled=flag||(!online && b.dataset.mode==='new');
 for(const id of [...settings,'random','tune','search','source'])$(id).disabled=flag;
 locked=flag;
 if(grown&&mode==='new')updateEditor();
 $('pattern').disabled=flag||mode!=='new';
 $('run').disabled=flag||!online||!valid;
 loading(flag?'Evaluating…':'');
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
$('tune').onclick=()=>{
 $('tuning').hidden=!$('tuning').hidden;
 $('tune').setAttribute('aria-expanded',String(!$('tuning').hidden));
};
for(const id of [...knobs,'seed',...(grown?c1Sliders:[])])$(id).oninput=()=>schedulePreview(id);
function schedulePreview(id){
 version++;clearOverlay();valid=false;$('run').disabled=true;indicators();loading('Updating…');
 result={};render();set('status','Updating preview…');
 clearTimeout(previewTimer);
 previewTimer=setTimeout(preview,grown&&id!=='seed'?650:350);
}
$('arm').onchange=render;
$('random').onclick=()=>{$('seed').value=Math.floor(Math.random()*1000000);preview()};
async function request(path,opts){
 const r=await fetch(path,path==='/status'?{...opts,signal:AbortSignal.timeout(6000)}:opts);const data=await r.json();
 if(!r.ok)throw Error(data.error||'Server unavailable');return data;
}
$('run').onclick=async()=>{
 if(mode==='new' && !$('seed').reportValidity())return;
 version++;
 const spec={key:mode==='new'?'new':$('network').value,level:+$('level').value,pattern:$('pattern').value.toLowerCase(),...design()};
 const previous=result;
 clearOverlay();busy(true);result={};render();set('status','Starting live evaluation…');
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
 }catch(e){
   result=previous;render();
   set('status','Live run unavailable. '+e.message);
   reconnectIfNeeded(e);
 }
 finally{bar.hidden=true;busy(false)}
};
function reconnectIfNeeded(error){
 if(!online||!(error instanceof TypeError||error.name==='TimeoutError'||error instanceof SyntaxError))return;
 online=false;
 set('health','Reconnecting…');
 busy(false);
 setTimeout(connect,1500);
}
async function connect(){
 try{await request('/status')}
 catch{
   set('health','Reconnecting…');
   setTimeout(connect,2000);
   return;
 }
 online=true;set('health','●  Local');busy(false);
 if(mode==='new')preview();
 else if($('status').textContent.startsWith('Live run unavailable.'))set('status','Reconnected. Run the comparison again.');
}
window.addEventListener('DOMContentLoaded',()=>{
 select('crop');
 if(live){set('health','Connecting…');connect()}
});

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
