const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
 const p=await browser.newPage({viewport:{width:1366,height:768}});
 const errors=[];
 p.on('pageerror',e=>{console.log(e);errors.push(e.message)});
 let sent;
 p.on('request',r=>{if(r.url().endsWith('/preview'))sent=r.postDataJSON()});
 await p.goto(process.env.ATLUS_URL||'http://127.0.0.1:8780/');
 await p.waitForSelector('#run:enabled');
 await p.evaluate(()=>{
   window.framesSeen=[];
   const watch=()=>{
     if(stage&&window.framesSeen.at(-1)!==stage.length)window.framesSeen.push(stage.length);
     requestAnimationFrame(watch);
   };
   requestAnimationFrame(watch);
 });
 await p.click('[data-mode=new]');
 await p.waitForSelector('#run .spinner');
 const ready=()=>p.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Preview'),null,{timeout:18000});
 await ready();
 const select=async key=>{
    await p.selectOption('#property',key);
    if(!['oneWay'].includes(key))await p.waitForSelector('.histogram:not(.pending) #profile rect',{state:'attached',timeout:3500});
   const advanced=await p.getAttribute('#advanced','aria-pressed')==='true';
   const counts=advanced?{amount:5,angles:5,parent:5,links:3,oneWay:1}:{amount:5,smooth:3,links:2,angles:3,parent:3,hierarchy:1,oneWay:1};
   assert.equal(await p.locator('.control:visible').count(),counts[key]??4);
 };
 const keys=await p.locator('#property option').evaluateAll(opts=>opts.map(o=>o.value));
 assert.equal(keys.length,8);
 assert.equal(await p.locator('#property optgroup').count(),4);
 assert.equal(await p.locator('[data-tier=primary]').count(),18);
 assert.equal(await p.locator('[data-tier=advanced]').count(),13);
 assert.equal(await p.locator('#linkShape,#forkShape,#oneWayShape,#forkScale,#forkSpread,#oneWayScale,#oneWaySpread').count(),0);
 assert.ok(await p.evaluate(()=>framesSeen.length>=3),JSON.stringify(await p.evaluate(()=>framesSeen)));
 assert.ok(await p.isHidden('#run .spinner'));
 assert.ok(await p.locator('#property option[value=orientation]').evaluate(o=>o.disabled&&o.hidden));
 const edited={};
 await p.screenshot({path:'controls.png'});
 assert.equal(await p.locator('#forks,#inspect,#property option[value=forks]').count(),0);
 await p.locator('#densitySkew').press('End');await ready();
 const shapes=new Set();
 for(const stop of [25,50,75,100]){
   await p.click('[data-stop="'+stop+'"]');await ready();
   assert.equal(sent.densityFamily,stop);
   assert.ok(await p.isHidden('#densityShape'));
   await p.waitForSelector('.histogram:not(.pending) #profile rect',{state:'attached'});
   shapes.add(await p.locator('#profile').innerHTML());
 }
 assert.equal(shapes.size,4);
 await p.screenshot({path:'power-law.png'});
 await p.locator('#morph').press('ArrowLeft');await ready();
 assert.equal(sent.densityFamily,99.9);
 await select('smooth');
 assert.ok(await p.isDisabled('#morph'));
 await p.selectOption('#property','amount');
 assert.equal(await p.inputValue('#morph'),'99.9');
 await p.click('[data-stop="0"]');await ready();
 assert.equal(await p.inputValue('#densitySkew'),'100');
 await p.click('#resetProperty');await ready();
 const shapeFrames=new Set();
 for(const id of ['densitySkew','densityShape']){
   const box=await p.locator('#'+id).boundingBox();
   await p.mouse.move(box.x+box.width*.5,box.y+box.height/2);
   await p.mouse.down();
   for(const t of [.1,.25,.55,.9,.5]){
     await p.mouse.move(box.x+box.width*t,box.y+box.height/2,{steps:4});
     await p.waitForTimeout(120);
     shapeFrames.add(await p.locator('#profile').innerHTML());
   }
   await p.mouse.up();
 }
 assert.ok(shapeFrames.size>=6);
 await p.locator('#densityShape').dispatchEvent('change');await ready();
 if(await p.isEnabled('#resetProperty')){await p.click('#resetProperty');await ready()}
 console.log('Distinct live distribution frames',shapeFrames.size);
 await select('smooth');
 assert.ok(await p.isDisabled('#smoothShape'));
 await p.screenshot({path:'constant.png'});
 for(const key of keys.filter(k=>!['orientation'].includes(k)))await select(key);
 await select('links');
 await p.locator('#links').press('Home');
 await ready();
 assert.ok(await p.evaluate(()=>changes.removed.length>0));
 await p.screenshot({path:'changed.png'});
 await p.click('#resetProperty');await ready();
 await select('oneWay');
 await p.locator('#oneWay').press('End');await ready();
 assert.ok(await p.evaluate(()=>changes.added.length>0));
 await p.screenshot({path:'arrows-changed.png'});
 await p.click('#resetProperty');await ready();
 await p.click('#advanced');
 for(const key of keys){
   await select(key);
   const inputs=p.locator('.control:visible input');
   for(let j=0;j<await inputs.count();j++){
      const slider=inputs.nth(j);
      const id=await slider.getAttribute('id');
      const value=id.endsWith('Scale')?61:[key==='amount'?23:54,38,67,61,71][j];
      assert.ok(await slider.isEnabled(),id);
      await slider.evaluate((el,v)=>{el.value=v;el.dispatchEvent(new Event('input',{bubbles:true}))},value);
      edited[id]=value;
   }
   await inputs.last().dispatchEvent('change');
   await ready();
   if(!['oneWay'].includes(key))await p.waitForSelector('.histogram:not(.pending) #profile rect',{state:'attached'});
   else assert.ok(await p.isHidden('#profile'));
   for(const [id,v] of Object.entries(edited))assert.equal(sent[id],v,id);
   console.log(key, 'OK');
 }
 assert.equal(Object.keys(edited).length,31);
 for(const key of keys){
   await select(key);
   for(const input of await p.locator('.control:visible input').all()){
     assert.equal(+await input.inputValue(),edited[await input.getAttribute('id')]);
   }
 }
 await select('orientation');
 await p.click('#advanced');
 assert.equal(await p.locator('[data-tier=advanced]:visible').count(),0);
 assert.ok(await p.evaluate(expected=>Object.entries(expected).every(([k,v])=>design()[k]===v),edited));
 await p.click('#advanced');
 await select('amount');
 await p.click('[data-stop="100"]');await ready();
 assert.equal(sent.densityFamily,100);
 await p.click('#run');await p.waitForSelector('#run:enabled',{timeout:60000});
 assert.match(await p.innerText('#runSummary'),/^Live/,await p.innerText('#status'));
 assert.equal(await p.evaluate(()=>Object.keys(result.pred).length),12);
 await select('angles');
 await p.screenshot({path:'controls-result.png'});
 for(const width of [1024,390,320]){
   await p.setViewportSize({width,height:840});
   await p.screenshot({path:'controls-'+width+'.png',fullPage:true});
   assert.ok(await p.evaluate(()=>document.body.scrollWidth<=innerWidth),String(width));
 }
 await p.click('#resetProperty');await ready();
 assert.equal(sent.angles,75);assert.equal(sent.angleSpread,0);
 assert.equal(sent.smooth,54);assert.equal(sent.smoothSpread,38);
 await p.setViewportSize({width:1366,height:768});
 await p.locator('#seed').fill('902');await p.locator('#seed').press('Tab');
 await p.waitForSelector('#canvas.ghost');
 await p.waitForFunction(()=>stage&&stage.length>0);
 await p.screenshot({path:'growth-stages.png'});
 await ready();
 await p.emulateMedia({reducedMotion:'reduce'});
 await p.evaluate(()=>window.framesSeen=[]);
 await p.locator('#seed').fill('73412');await p.locator('#seed').press('Tab');await ready();
 assert.deepEqual(await p.evaluate(()=>framesSeen),[]);
 assert.ok(await p.isHidden('#edits'));
 assert.deepEqual(errors,[]);
 console.log('All 31 values preserved, live scoring and scoped reset passed');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
