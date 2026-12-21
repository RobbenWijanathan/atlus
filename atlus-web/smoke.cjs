const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
 const p=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[];
 p.on('pageerror',e=>{console.error(e);errors.push(e.message)});
 await p.goto(process.env.ATLUS_URL||'http://127.0.0.1:8765/');
 await p.waitForSelector('#run:enabled',{timeout:5000});
 const table=()=>p.locator('tbody').innerText();
 assert.equal(await p.locator('details').count(),0);
 assert.equal(await p.locator('#sourceNote,#mapStats,#subtitle,#times,#rank').count(),0);
 assert.match(await p.innerText('#type'),/Major roads only/);
 assert.match(await p.innerText('#runSummary'),/184 of 250/);
 assert.match(await p.innerText('#accounting'),/42 no route/);

 const first=await table();
 const checkFlow=async()=>{
   assert.ok(await p.evaluate(()=>Object.keys(maps).every(k=>{
     const {paths,directions}=flowBank[k];
     return paths.length && paths.every(path=>path.slice(2).every(id=>{
       const i=Math.abs(id)-1;
       return !!maps[k].roads[i] && (!directions[i] || directions[i]===Math.sign(id));
     }));
   })));
   assert.ok(await p.evaluate(()=>{
     const line=[[[0,0],[8,0],[8,2]]],segments=[];
     traceRoads(line,[.1,.7,-1],(...a)=>segments.push(a.slice(0,4)));
     return JSON.stringify(segments)==='[[8,1,8,0],[8,0,3,0]]';
   }));
   assert.equal(await p.getAttribute('#flowToggle','aria-pressed'),'true');
   assert.equal(await p.locator('.layers').innerText(),'');
   assert.ok(await p.isVisible('#flow'));
   const checkStrokes=async()=>assert.ok(await p.evaluate(()=>{
     const roads=ctx.getImageData(0,0,canvas.width,canvas.height).data;
     const overlay=ink.getImageData(0,0,flow.width,flow.height).data;
     let painted=0;
     for(let i=3;i<overlay.length;i+=4)if(overlay[i]>20){
       painted++;
       if(roads[i]<100)return false;
     }
     return painted>100;
   }));
   await checkStrokes();
   const image=await p.evaluate(()=>flow.toDataURL());
   await p.waitForFunction(img=>flow.toDataURL()!==img,image);
   await p.click('#plus');await checkStrokes();await p.click('#reset');
   await p.click('#flowToggle');
   assert.ok(await p.isHidden('#flow'));
   await p.click('#flowToggle');
   await p.selectOption('#level','4');
   await p.emulateMedia({reducedMotion:'reduce'});
   await p.waitForSelector('#flow',{state:'hidden'});
   await p.emulateMedia({reducedMotion:'no-preference'});
   await p.waitForSelector('#flow',{state:'visible'});
   await p.selectOption('#level','0');
   assert.equal(await table(),first);
 };
 await checkFlow();
console.log(first);
 await p.screenshot({path:'demo.png'});
 for(const [width,height] of [[1366,768],[1440,900]]){
  await p.setViewportSize({width,height});
  const bottom=await p.locator('#runSummary').evaluate(el=>el.getBoundingClientRect().bottom);
  assert.ok(bottom<=height,'Trip counts bottom '+bottom+' at '+height);
 }
 assert.equal(await p.inputValue('#network'),'jakarta__indonesia');
 assert.equal(await p.locator('#network option').count(),168);
 assert.equal(await p.locator('dialog,#errorChart').count(),0);
 assert.equal(await p.getByText('How to read these scores').count(),0);
 assert.ok(await p.evaluate(()=>document.querySelector('#comparison').getBoundingClientRect().top>=document.querySelector('table').getBoundingClientRect().bottom));
 const charts=async()=>{
   assert.ok(await p.isVisible('aside #comparison'));
   assert.equal(await p.locator('#currentError').innerText(),'0.53 points above SUMO');
   assert.match(await p.locator('#means').textContent(),/1.47 pts.*3.84 pts/);
   assert.equal((await p.locator('#hist strong').allTextContents()).reduce((a,x)=>a+Number(x),0),89);
   await p.locator('#comparison').screenshot({path:'errors.png'});
   assert.ok(await p.locator('#means').isVisible());
   await p.click('[data-model="G"]');
   assert.match(await p.locator('#currentError').innerText(),/^0.32/);
   await p.click('#missCase');
   assert.equal(await p.inputValue('#level'),'4');
   assert.match(await table(),/30.11/);
   assert.ok(await p.isVisible('aside #comparison'));
   assert.equal(await p.locator('#hist .highlight span').innerText(),'10+');
   assert.match(await p.locator('#means').textContent(),/4.04 pts.*8.02 pts/);
   await p.click('[data-model="N"]');
   await p.click('#closeCase');
   assert.equal(await table(),first);
 };
 await charts();
 for(const arm of ['real','synthetic','mixed']){
   await p.selectOption('#arm',arm);
   assert.ok(await p.isVisible('aside #comparison'));
   for(const model of ['G','T','C','N']){
     await p.click('[data-model="'+model+'"]');
     assert.equal(await p.locator('#hist .highlight').count(),1);
     assert.match(await p.getAttribute('#hist','aria-label'),/of 89/);
   }
 }
 if(process.argv.includes('--charts'))return;
 await p.click('#backdrop');assert.equal(await p.getAttribute('#backdrop','aria-pressed'),'false');await p.click('#backdrop');
 await p.fill('#search','doesnotexist');assert.ok(await p.isHidden('#comparison'));assert.ok(await p.isDisabled('#run'));
 await p.fill('#search','Yerevan');await p.selectOption('#network','yerevan__armenia-2-0');
 await p.screenshot({path:'district.png'});
 await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:60000});
 assert.match(await p.locator('#runSummary').innerText(),/^Live/,await p.innerText('#status'));
 await p.fill('#search','Paris');await p.selectOption('#level','4');
 assert.match(await p.locator('#runSummary').innerText(),/^Recorded/);
 const paris=await table();
 await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:260000});
 assert.match(await p.locator('#runSummary').innerText(),/^Live/,await p.innerText('#status'));
 assert.equal(await table(),paris);
 console.log('Paris heavy replay passed');
 await p.selectOption('#level','0');await p.fill('#search','Jakarta');
 assert.deepEqual(await p.locator('nav button').allTextContents(),['Real','Generate']);
 for(const mode of ['crop','new']){
 if(mode==='new')await p.setViewportSize({width:1366,height:768});
 await p.click('[data-mode="'+mode+'"]');
 if(mode==='new'){
   assert.equal(await p.inputValue('#count'),'3');
   const ready=()=>p.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Preview'));
   await ready();
   assert.equal(await p.getAttribute('#flowToggle','aria-pressed'),'true');
   const frames=new Set(),routes=new Set();
   for(const pattern of ['Local','Cross','Inbound','Distributed']){
     await p.selectOption('#pattern',pattern);await ready();
     assert.ok(await p.isVisible('#flow'));
     assert.ok(await p.evaluate(()=>drawing.paths.length>0 && drawing.paths.every(path=>path.slice(2).every(id=>{
       const dir=drawing.directions[Math.abs(id)-1];
       return !dir || dir===Math.sign(id);
     }))));
     routes.add(await p.evaluate(()=>JSON.stringify(drawing.paths)));
     assert.equal(await p.getAttribute('#flow','data-pattern'),pattern);
     const atFixedTime=await p.evaluate(()=>{
       const real=performance.now;
       performance.now=()=>1200;
       try{paint();return flow.toDataURL()}finally{performance.now=real}
     });
     frames.add(atFixedTime);
     await p.screenshot({path:pattern.toLowerCase()+'.png'});
   }
   assert.equal(frames.size,4);assert.equal(routes.size,4);
   await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:60000});
   assert.match(await p.locator('#runSummary').innerText(),/^Live/,await p.innerText('#status'));
   assert.ok(await p.isVisible('#flow'));
   await p.screenshot({path:'metro.png'});
   await p.click('#edit');
   await p.locator('#local-rings').evaluate(el=>{el.value=3;el.dispatchEvent(new Event('change'))});
   await ready();await p.click('#copyStyle');await ready();
   assert.ok(await p.evaluate(()=>metroDesign().regions.every(b=>b.rings===3)));
   await p.screenshot({path:'regions.png'});
   await p.selectOption('#structure','belt');await ready();
   await p.selectOption('#count','5');await ready();
   await p.locator('#regions button').nth(3).click();
   await p.selectOption('#localStyle','City profile');await ready();
   assert.equal(await p.evaluate(()=>drawing.stats.centers.length),5);
   await p.selectOption('#count','1');
   assert.equal(await p.locator('#reference option').count(),342);
   for(const style of ['Irregular rings','Multiple centers','City profile']){
     await p.selectOption('#preset',style);
     await p.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Preview'));
     if(style==='Irregular rings')assert.ok(await p.evaluate(()=>drawing.stats.orbital.length>0));
     if(style==='Multiple centers')assert.equal(await p.evaluate(()=>drawing.stats.centers.length),4);
     if(style==='City profile')assert.equal(await p.inputValue('#reference'),'aachen__germany');
     await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:60000});
     assert.match(await p.locator('#runSummary').innerText(),/^Live/,await p.innerText('#status'));
     console.log(style,await table());
     assert.ok(await p.isVisible('aside #comparison'));

     assert.match(await p.locator('#type').innerText(),/^Generated/);
     await p.screenshot({path:style.replace(' ','-')+'.png'});
     assert.ok(await p.locator('tr.ref').evaluate(el=>el.getBoundingClientRect().bottom<=innerHeight));
   }
 }
 if(mode==='crop'){
   await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:60000});
   assert.equal(await table(),first);
   console.log('Jakarta live replay passed');
 }
 }
 await p.goto(require('node:url').pathToFileURL(process.cwd()+'/Atlus Offline.html').href);
 assert.deepEqual(await p.locator('nav button').allTextContents(),['Real','Generate']);
 assert.equal(await p.evaluate(()=>Object.values(library).every(c=>Object.values(c.runs).every(r=>Object.keys(r.pred).length===12 && Number.isFinite(r.ref.service)))),true);
 assert.equal(await table(),first);
 assert.ok(await p.evaluate(()=>Object.values(maps).every(c=>c.runs[4] && c.runs[0])));
 assert.ok(await p.isDisabled('#run'));
 await charts();
 await checkFlow();
 await p.setViewportSize({width:390,height:850});
 assert.ok(await p.evaluate(()=>document.body.scrollWidth<=innerWidth));
 assert.ok(await p.isVisible('aside #comparison'));
 assert.ok(await p.locator('#comparison').evaluate(el=>el.scrollWidth<=el.clientWidth));
 assert.deepEqual(errors,[]);
 console.log('Live and offline passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
