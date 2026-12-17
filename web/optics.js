'use strict';
let opticSample,bench,angularResult;
function opticOption(){
 return '<label><input type="checkbox" id="optics"> Include eye reflections</label><small>Follow the center dot before reading. Save relative glint and pupil traces locally with this trial. Coverage depends on lighting and camera detail.</small>'
}
function optPlot(s,i,j,title){
 const rows=s.trace, duration=Math.max(1,rows.at(-1)?.[0]||1);
 const max=Math.max(1,...rows.map(r=>Math.max(Math.abs(r[i]),Math.abs(r[j]))));
 function line(k,color){
  let prev=null;
  let d=rows.map(r=>{
   if(r[k]==null){prev=null;return ''}
   const cmd=prev==null||r[0]-prev>120?'M':'L';prev=r[0];
   return cmd+(54+r[0]/duration*624).toFixed(1)+' '+(75-r[k]/max*54).toFixed(1)
  }).join(' ');
  return d?`<path d="${d}" fill="none" stroke="${color}" stroke-width="1.7"/>`:''
 }
 return `<div class="plot"><b>${title}</b><svg viewBox="0 0 700 166" aria-label="${title}"><rect x="54" y="12" width="624" height="126" fill="#f3f7f6"/><path d="M54 75H678" stroke="#9bbab5"/>
 <g font-size="12" fill="#486564"><text x="1" y="24">+${fmt(max)}</text><text x="24" y="79">0</text><text x="1" y="132">−${fmt(max)}</text><text x="54" y="156">0 s</text><text x="631" y="156">${fmt(duration/1000)} s</text></g>
 ${line(i,'#00796a')}${line(j,'#c27520')}</svg></div>`
}
function optSummary(s,open=false){
 if(!s)return '';
 return `<details ${open?'open':''}><summary>Eye reflections · ${s.valid} / ${s.frames} usable</summary>
 ${s.reason?'<p class="callout warm">'+safe(s.reason)+'</p>':''}
 <small>Image left in green · image right in amber. Offsets use percent of iris diameter from the center reference. Gaps mark unavailable data.</small>
 ${s.valid?optPlot(s,1,3,'Horizontal shift')+optPlot(s,2,4,'Vertical shift'):''}
 ${s.pupil_frames?optPlot(s,5,6,'Pupil relative to glint · X in green and Y in amber'):''}
 ${row('Apparent pupil change',s.pupil_change==null?'Unavailable':fmt(s.pupil_change)+'%')}
 ${row('Usable pupil frames',s.pupil_frames)}${row('Possible blinks',s.blinks)}
 ${Object.entries(s.rejected).map(([a,b])=>row('Excluded · '+safe(a),b)).join('')}
 <small>Changes in focus, head pose and exposure can move the measured center. An offset cannot measure refractive error or mood.</small></details>`
}
function optPage(){
 const s=opticSample;
 return intro('Eye reflections','Check whether both eyes give a repeatable response in ordinary room light.',btn('Load example','optDemo')+btn('Camera check','optStart','primary'))+
 `<dl class="metrics">${stat('Data',s.synthetic?'Synthetic':'Webcam',s.synthetic?'Software test only':'Local camera check')}
 ${stat('Usable pairs',pct(s.valid,s.frames),s.valid+' of '+s.frames+' frames')}
 ${stat('Iris diameter',fmt(s.iris_px)+' px','Median image size')}
 ${stat('Repeatability',s.repeatable?'Passed':'Unresolved','Reversed left and right sweeps')}</dl>
 <div class="grid"><div class="stack"><section><h2>Center and return</h2>
 <p>${s.synthetic?'Simulated eye images test the measurement code. Use Camera check for a real result.':'Your check stays in memory. Export it before closing to keep a copy.'}</p>
 ${s.targets.map(t=>row(safe(t.name),t.offset==null?'Missing':fmt(t.offset)+'%')).join('')}
 ${row('Noise floor',s.floor==null?'—':fmt(s.floor)+'%')}
 ${row('Observed range',s.excursion==null?'—':fmt(s.excursion)+'%')}
 <div class="gap">${btn('Export trace ↓','optSave')}</div></section>
 <section><h2>What a pass means</h2><p>Both sides repeated and the center stayed close to the reference. Reading accuracy requires a separate blind test.</p><p>To compare predictions, enable reflections during training and testing. The secondary score needs two usable traces per candidate.</p>
 ${btn('Go to alphabet','goto:letter','ghost')}</section></div>
 <section><div class="row"><h2>Binocular trace</h2>${tag(s.synthetic?'Example':'Live check','muted')}</div>${optSummary(s,true)}</section></div>`
}
function extraPanel(d){
 const m=state[d.task],r=d.result,e=r?.evidence;
 let html=optSummary(d.signal.optics);
 if(r?.optical)html+=row('With eye reflections · experimental',short(d.names[r.optical.top]));
 if(m.pairedOptics)html+=row('Paired top choices · gaze / with reflections',pct(m.opt_gaze,m.pairedOptics)+' / '+pct(m.opt_joint,m.pairedOptics)+' · n = '+m.pairedOptics);
 if(r?.relative?.length){
  html+='<details open><summary>Ordered movement alone</summary><small>Relative jumps and pauses in sequence. Lower distances are closer. This comparison uses your own library.</small>'+r.relative.map(v=>row(short(d.names[v.id]),v.distance.toFixed(3))).join('')+(m.ordered?row('Paired top choices · original / ordered',pct(m.reference_hits,m.ordered)+' / '+pct(m.order_hits,m.ordered)+' · n = '+m.ordered):'')+'</details>'
 }
 if(d.task==='letter'){
  let cells='';
  if(d.trajectory100){
   const names=['X','Y','Speed','Dir X','Dir Y'];
   names.forEach((n,j)=>{
    cells+=`<text x="0" y="${20+24*j}" font-size="13" fill="#415453">${n}</text>`;
    for(let i=0;i<20;i++){
     let v=d.trajectory100[i*5+j];
     cells+=`<rect x="${54+i*30}" y="${6+j*24}" width="28" height="21" rx="2" fill="${v<0?'#c26d22':'#067364'}" opacity="${.12+.88*Math.min(1,Math.abs(v)/[400,100,4400,1,1][j])}"><title>${n} · ${i*90-200} ms · ${v}</title></rect>`
    }
   })
  }
  html+=`<details open><summary>100 trajectory coordinates</summary>${cells?'<div class="plot"><svg viewBox="0 0 670 132">'+cells+'</svg></div><small>−200 to 1,600 ms · 20 intervals × 5 measures. Green is positive, amber negative. Interpolation adds no new frames.</small>':'<small>Tracking gaps prevent a continuous comparison.</small>'}
  ${e?`<h3>Secondary ranking · ${e.top} then ${e.runner}</h3><small>Each row removes one group from the comparison. Net wins count extra correct top choices across ${m.geometry_trials} blind trials.</small>
  <table><tr><th>Group</th><th>Alone</th><th>Without</th><th>Net wins</th></tr>${Object.keys(e.alone).map(k=>`<tr><td>${k}</td><td>${e.alone[k]}</td><td>${e.without[k]}</td><td>${m.effects[k]??'—'}</td></tr>`).join('')}</table>
  <small>All candidates by distance</small>${Object.entries(e.scores).map(([k,v])=>k+' '+v.toFixed(2)).join(' · ')}`:'<small>Compare feature groups after two continuous examples per letter and a fresh prediction.</small>'}</details>`
 }
 return html
}
function benchPage(){
 const b=bench.validation,f=b.full,c=f.selective;
 const show=v=>pct(v.accuracy,1), r=angularResult;
 const name=k=>safe(k.replaceAll('_',' '));
 const signed=x=>(x>0?'+':'')+fmt(100*x);
 const sorted=Object.entries(f.effects).sort((a,b)=>b[1].delta-a[1].delta);
 const rows=[['All events',f.all],['First 250 events',b.fixed.all],['Events shuffled',b.shuffled.all],['Extent features alone',bench.rhythm.extent]];
 return intro('Which text was read?','Four known SB-SAT documents · 90 readers · research eye tracker',btn('Download results ↓','optReport')+btn('Test angular CSV','optImport','primary'))+
 `<dl class="metrics">${stat('All readings',show(f.all),'297 correct out of 360')}
 ${stat('Accepted only',show(c),'231 correct out of 252')}
 ${stat('Coverage',show({accuracy:c.coverage}),'108 readings withheld')}
 ${stat('First 250 events',show(b.fixed.all),'184 correct out of 360')}</dl>
 ${r?`<section class="gap"><div class="row"><h2>${r.accepted?'Match · '+safe(r.top):'Withheld · closest is '+safe(r.top)}</h2>${tag(r.n+' movements')}</div>
 <p>Score gap ${r.margin.toFixed(4)} · cutoff ${r.cutoff.toFixed(4)}. Scores have no probability interpretation. Unseen documents can produce confident false matches.</p>
 ${r.labels.map((n,i)=>row(safe(n),r.scores[i].toFixed(4))).join('')}
 <details><summary>Contribution to the gap between the top two scores</summary>${r.support.map(v=>row(name(v.name),v.contribution.toFixed(5))).join('')}</details></section>`:''}
 <div class="decoder gap"><div class="stack"><section><div class="row"><h2>What changes the result?</h2>${tag('Chance · 25%','muted')}</div>
 <p>Preserving the order of horizontal and vertical jumps helped identify the document. Its formatting may explain part of the result.</p>
 ${rows.map(([k,v])=>row(k,show(v))+`<div class="axisbar"><div style="width:${100*v.accuracy}%"></div></div>`).join('')}
 <small>All readings scored in five folds. Entire readers stay together. The short and shuffled controls each train on their own input format.</small>
 <details open><summary>Which signals helped?</summary>
 <p class="note">Change in percentage points when each group is included. Intervals resample readers. All ten touch or cross zero.</p>
 <table><tr><th>Feature group</th><th>Gain</th><th>95% interval</th></tr>${sorted.map(([k,v])=>`<tr><td>${name(k)}</td><td>${signed(v.delta)}</td><td>${v.delta_ci.map(signed).join(' to ')}</td></tr>`).join('')}</table></details>
 <details><summary>Explore all 100 earlier measurements</summary><small>Each field scored separately on the first 250 events. Screening many fields can produce lucky winners.</small>
 <table><tr><th>Family</th><th>Measurement</th><th>Accuracy</th></tr>${[...bench.hundred.features].sort((a,b)=>b.correct-a.correct).map(v=>`<tr><td>${safe(v.group)}</td><td>${safe(v.feature)}</td><td>${show(v)}</td></tr>`).join('')}</table></details></section></div>
 <div class="stack"><section><h2>Can we reach 90%?</h2><p>Only on the accepted subset of complete recordings. Its 95% interval is 87.4% to 95.3%. With the first 250 events, accepted accuracy was ${show(b.fixed.selective)}.</p>
 <p>A smaller gap between the two best scores triggers a withheld call. Each cutoff was fitted on training readers.</p>
 ${c.by_class.map((v,i)=>row(['Dickens','Flytrap','Genome','North Pole'][i],v.correct+' / '+v.called+' accepted')).join('')}
 </section><section><h2>Limits of this test</h2><p>Each title was in training. These results do not establish letter recognition, webcam accuracy or recovery of new wording.</p><p><a href="/review.html" target="_blank" rel="noreferrer">Read the literature review ↗</a></p>
 ${btn('Review unknown text','goto:motion','ghost')}<p>${link('https://github.com/ahnchive/SB-SAT','SB-SAT source data ↗')}</p></section></div></div>`
}
async function optAction(a){
 if(a==='optDemo'){opticSample=await api('optics');render();return}
 if(a==='optStart')return dialog('Check eye reflections','<p>Use ordinary room lighting and keep your head still. Press Space in the preview and follow seven dots for about ten seconds. Esc cancels. No video is saved.</p><label>Camera<select id="optCamera">'+[0,1,2,3,4,5].map(n=>'<option>'+n+'</option>').join('')+'</select></label>',btn('Cancel','close')+btn('Open webcam','optRun','primary'));
 if(a==='optRun')return progress(await api('start',{task:'optics',device:+$('optCamera').value}));
 if(a==='optSave')return saveFile('eye-reflections-'+(opticSample.synthetic?'example':'check')+'.csv',[opticSample.columns,...opticSample.trace].map(a=>a.join(',')).join('\n'));
 if(a==='optReport')return saveFile('eyetrack-comparison.json',JSON.stringify(bench,null,2));
 if(a==='optImport')return dialog('Identify one known document','<p>Use a complete research tracker recording for Dickens, Flytrap, Genome or North Pole. This four-choice model cannot identify an unknown title. It has already trained on the 90 qualifying SB-SAT readers.</p><label>Angular movement CSV<input type="file" accept=".csv" id="angularFile"></label><p class="mono">angle_deg,amplitude_deg,speed_deg_s,hold_ms</p><small>250–5,000 rows in time order. Use right = 0°, positive up, mean angular speed and following fixation duration. Use the original layout. A webcam iris trace uses different units. Files stay in memory.</small>',btn('Cancel','close')+btn('Score recording','optScore','primary'));
 if(a==='optScore'){
  const f=$('angularFile').files[0];if(!f||f.size>3000000)throw Error('Select a CSV under 3 MB.');
  angularResult=await api('angular',{csv:await f.text()});modal.close();render()
 }
}
