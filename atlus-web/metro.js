const metro=()=>+$('count').value>1;
const letter=i=>'ABCDEF'[i];
const locals=[
 [3.05,1,55,2,60,15,85,25,3],
 [2.3,1,55,0,60,25,85,85,3],
 [3.4,1,55,1,60,92,85,35,3],
 [2.85,2,65,0,45,40,55,50,3]
];
const localColors=['#8fefdc','#99c2ff','#c3b6ff','#b0df8b','#f2b58e','#91e4fa'];
let selected=0;
const localFields=knobs.map(([name])=>'local-'+name);
$('localKnobs').innerHTML=knobs.map(([key,label,min,max,step=1])=>
 '<label>'+(key==='centers'?'Subcenters':label)+'<output id="val-'+key+'"></output><input type="range" id="local-'+key+'" min="'+min+'" max="'+max+'" step="'+step+'"></label>').join('');
function styleValues(style,city){
 const p=profiles[city];
 const values=style===4?[Math.round(100*p.degree)/100,1,85,0,0,Math.round(100*p.alignment),85,Math.min(100,Math.round(400*p.hist[0])),3]:locals[style];
 return {style,reference:style===4?city:'',...Object.fromEntries(knobs.map(([key],i)=>[key,values[i]]))};
}
const blocks=Array.from({length:6},(_,i)=>({nodes:76,offset:100*(i+1),...styleValues([0,1,2,3,0,1][i])}));
function metroDesign(){
 const seed=+$('seed').value;
 const regions=blocks.slice(0,+$('count').value).map(({offset,style,...fields})=>({...fields,seed:(seed+offset)%1000000}));
 return {generator:'metro',km:+$('km').value,seed,regions,links:+$('links').value,structure:$('structure').value};
}
function regionEditor(){
 const b=blocks[selected];
 $('localStyle').selectedIndex=b.style;
 $('localNodes').value=b.nodes;
 $('localPick').hidden=b.style!==4;
 $('localCity').value=b.reference||'aachen__germany';
 for(const [key] of knobs){
   $('local-'+key).value=b[key];set('val-'+key,b[key]);
 }
 $('reroll').title=('Local seed '+((+$('seed').value+b.offset)%1000000)+' · Applying settings keeps each region’s seed and position.');
 set('edit',($('editor').hidden?'Edit region ':'Close editor · ')+letter(selected));
 $('regions').replaceChildren(...blocks.slice(0,+$('count').value).map((block,i)=>{
   const button=document.createElement('button');
   button.className=i===selected?'chosen':'';
   button.style.setProperty('--local',localColors[i]);
   button.textContent=letter(i)+' · '+block.rings+(block.rings===1?' ring':' rings');
   button.onclick=()=>{selected=i;regionEditor();paint()};
   return button;
 }));
}
$('edit').onclick=()=>{$('editor').hidden=!$('editor').hidden;regionEditor();paint()};
$('count').onchange=()=>{selected=Math.min(selected,+$('count').value-1);regionEditor();preview()};
$('localStyle').onchange=$('localCity').onchange=()=>{
 Object.assign(blocks[selected],styleValues($('localStyle').selectedIndex,$('localCity').value));
 regionEditor();preview();
};
$('localNodes').onchange=()=>{
 if(!$('localNodes').checkValidity()){$('localNodes').value=blocks[selected].nodes;return}
 blocks[selected].nodes=+$('localNodes').value;preview();
};
for(const [key] of knobs){
 const input=$('local-'+key);
 input.oninput=()=>{
   set('val-'+key,input.value);blocks[selected][key]=+input.value;
   clearTimeout(previewTimer);version++;valid=false;$('run').disabled=true;
   result={};render();set('status','Updating region '+letter(selected)+'…');
   previewTimer=setTimeout(preview,220);
 };
 input.onchange=()=>{blocks[selected][key]=+input.value;regionEditor();preview()};
}
$('copyStyle').onclick=()=>{
 for(const b of blocks.slice(0,+$('count').value))Object.assign(b,blocks[selected],{offset:b.offset});
 regionEditor();preview();
};
$('reroll').onclick=()=>{blocks[selected].offset=Math.floor(Math.random()*1000000);regionEditor();preview()};
$('remix').onclick=()=>{
 for(const b of blocks.slice(0,+$('count').value)){
   Object.assign(b,styleValues(Math.floor(Math.random()*4)),{
     offset:Math.floor(Math.random()*1000000),nodes:56+Math.floor(Math.random()*45),
     rings:Math.floor(Math.random()*4),warp:Math.floor(Math.random()*101),
     degree:(220+Math.floor(Math.random()*145))/100});
 }
 regionEditor();preview();
};
