'use strict';
let seedDemo=null,demoChoice='120',axis=0,cursor=1.5,animation;
const variants=[['legacy','Original','30 Hz'],['linear','Refined','30 Hz'],['60','Cubic','60 Hz'],['120','Cubic','120 Hz'],['240','Cubic','240 Hz']];
function seedRate(){return seedDemo.methods[demoChoice].hz}
function seedPage(){
 cancelAnimationFrame(animation);
 const d=seedDemo,m=d.methods[demoChoice],truth=d.truth,a=d.alignment;
 const digits=v=>Number(v).toFixed(2);
 const scale=axis?800:1200, x=t=>52+706*t/3, y=v=>245-v*221/scale;
 const curve=(points,rate)=>points.map((p,i)=>x(i/rate).toFixed(2)+','+y(p[axis]).toFixed(2)).join(' ');
 let grid='',dots='';
 for(let i=0;i<=4;i++){
   const v=i*scale/4;
   grid+=`<path d="M52 ${y(v)}h706" stroke="#32535a"/><text x="42" y="${y(v)+5}" text-anchor="end">${v}</text>`
 }
 for(let j=0;j<=6;j++)grid+=`<text x="${x(j/2)}" y="270" text-anchor="middle">${j/2}s</text>`;
 for(let k=0;k<d.source_count;k++)dots+=`<circle cx="${x(k/30)}" cy="${y(truth[k*8][axis])}" r="2.7" fill="#c5d8ff"/>`;
 stage.innerHTML=intro('Seed 1 · Signal decoder','One simulated reading path. Compare five reconstructions from the same sparse matrix.',
 '<button id="savePath">Save CSV ↓</button>'+(window.standalone?'':btn('Open in 3D ↗','seed3d','primary')))+
 `<dl class="metrics">${stat('Encoder input',d.source_count+' points','30 Hz over 3 seconds')}
 ${stat('Decoded grid',m.hz+' Hz',m.count+' positions · '+(m.count-d.source_count)+' added')}
 ${stat('Held-out error',digits(m.hidden_rmse)+' px','RMSE on 630 withheld points')}
 ${stat('Input grid error',digits(m.native_rmse)+' px','RMSE on 91 source points')}</dl>
 <div class="decoder"><section>
 <div class="row"><h2>Position over time</h2><div class="axis"><button id="axis0" aria-pressed="${!axis}">X</button><button id="axis1" aria-pressed="${!!axis}">Y</button></div></div>
 <div class="osc">
 <div class="tagrow"><span><b class="dot"></b>240 Hz reference</span><span><b class="dot"></b>30 Hz input</span><span><b class="dot"></b>Decoder</span></div>
 <svg viewBox="0 0 790 286" role="img" aria-label="${axis?'Vertical':'Horizontal'} position in pixels over three seconds">
 <g fill="#b5cccf" font-size="15">${grid}</g>
 <polyline points="${curve(truth,240)}" fill="none" stroke="#66e2bc" stroke-width="2.6" stroke-dasharray="6 3"/>
 <polyline points="${curve(m.path,m.hz)}" fill="none" stroke="#ffba65" stroke-width="2.7" stroke-linejoin="round"/>
 ${dots}<path id="timeLine" stroke="#ffffff99" stroke-dasharray="3 5"/><circle id="probeDot" r="5" stroke="#fff" stroke-width="1.5" fill="#ec993a"/></svg>
 </div>
 <div class="playline"><button id="playPath">Play</button><input aria-label="Inspect position at time" id="moment" type="range" min="0" max="${m.count-1}" value="${Math.round(cursor*m.hz)}"><output id="readout"></output></div>
 <small>Added positions are estimates between decoded samples. They cannot reveal faster eye movements than the camera captured.</small>
 </section><section class="variants"><div class="row"><h2>Compare outputs</h2>${tag('Synthetic','warn')}</div>
 <p class="note">Choose a row to inspect its path. Lower error is better.</p>
 <div class="row kicker"><span>Decoder</span><span>Held-out RMSE</span></div>
 ${variants.map(([id,label,rate])=>`<button data-method="${id}" aria-pressed="${demoChoice===id}"><span>${label} <small>${rate}</small></span><b>${digits(d.methods[id].hidden_rmse)} px</b></button>`).join('')}
 <small>Refinement uses the retained Fourier coefficients. Cubic interpolation then adds points to the refined path.</small>
 </section></div>
 <div class="decoder gap"><section><div class="row"><h2>Candidate landings</h2>${tag('30 Hz analysis','muted')}</div>
 <div class="split gap"><div><h3>Known layout</h3><p class="mono">${text(d.sample_text)}</p></div><div><h3>Supported positions</h3><p class="mono">${text(a.mask)}</p></div></div>
 <div class="rule"></div><div class="split"><div><h3>Local argmax</h3><p class="mono">${safe(a.local)}</p></div><div><h3>Viterbi argmax</h3><p class="mono">${safe(a.sequences[0])}</p></div></div>
 <small>Dots indicate skipped or ambiguous positions. The known layout supplies the letters. Changing the output grid adds no evidence.</small></section>
 <section><h2>Reproduce this run</h2><p>Seed 1 keeps every eighth reference point. The encoder keeps ${d.keep} of 9 frequency bins per axis and window.</p>
 <small>All paths are scored on the same hidden times by joining output points with straight lines. This is one simulation, with no human accuracy estimate.</small>
 <button id="saveCode" class="gap">Save sparse matrix ↓</button></section></div>`;
 document.querySelectorAll('[data-method]').forEach(b=>b.onclick=()=>{demoChoice=b.dataset.method;seedPage()});
 [0,1].forEach(j=>$('axis'+j).onclick=()=>{axis=j;seedPage()});
 const slider=$('moment'),play=$('playPath');
 function inspect(i){
   cursor=i/m.hz;slider.value=i;
   $('timeLine').setAttribute('d','M'+x(cursor)+' 15V247');
   $('probeDot').setAttribute('cx',x(cursor));$('probeDot').setAttribute('cy',y(m.path[i][axis]));
   $('readout').textContent=cursor.toFixed(3)+' s  ·  '+Math.round(m.path[i][axis])+' px';
 }
 function pause(){cancelAnimationFrame(animation);play.textContent='Play'}
 slider.oninput=()=>{pause();inspect(+slider.value)};
 play.onclick=()=>{
   if(play.textContent==='Pause')return pause();
   const start=performance.now()-(cursor>=3?0:cursor)*1000;play.textContent='Pause';
   function step(now){
     if(!slider.isConnected)return;
     inspect(Math.max(0,Math.min(m.count-1,Math.round((now-start)*m.hz/1000))));
     if(cursor>=3)pause();else animation=requestAnimationFrame(step);
   }
   animation=requestAnimationFrame(step)
 };
 inspect(+slider.value);
 $('saveCode').onclick=()=>saveFile('seed-1.matrix.json',JSON.stringify(d.matrix));
 $('savePath').onclick=()=>saveFile('seed-1-'+demoChoice+'.csv','time_ms,decoded_x_px,decoded_y_px,on_input_grid,synthetic\n'+m.path.map(([u,v],i)=>[(1000*i/m.hz).toFixed(5),u,v,Number(i%(m.hz/30)===0),1].join(',')).join('\n')+'\n')
}
function facePanel(d){
 if(!d.signal?.face_enabled)return '';
 const f=d.signal.face,c=d.result?.combined,name=id=>id==null?'Unknown':short(d.names[id]||id);
 if(!f)return '<div class="callout gap">Too few stable face measurements. Only gaze is available.</div>';
 return `<div class="rule"></div><div class="row"><h2>Facial movement</h2>${tag(f.discernible+' of '+f.channels.length+' above threshold',f.discernible?'':'muted')}</div>
 <small>${f.n} valid frames · ${pct(f.coverage,1)} tracked. Changes are relative to calibration. Percentages use the distance between the outer eye corners.</small>
 ${c?.available?`<div class="callout gap">${row('Gaze alone',name(d.result.choice))}${row('Gaze + face',name(c.choice))}<small>Experimental score · 85% gaze and 15% facial movement. ${safe(c.reason)}</small></div>`:`<p class="note">${safe(c?.reason||'Training example saved for later comparison.')}</p>`}
 <details><summary>Inspect tilt, brows, lids and mouth</summary><div class="scroll"><table><thead><tr><th>Channel</th><th>Offset</th><th>90–10% range</th><th>Threshold</th><th>Change</th></tr></thead><tbody>
 ${f.channels.map(r=>`<tr><td>${safe(r.name)}</td><td>${fmt(r.offset)}${r.unit}</td><td>${fmt(r.range)}${r.unit}</td><td>${fmt(r.threshold)}${r.unit}</td><td>${r.visible?tag('Visible'):'—'}</td></tr>`).join('')}
 </tbody></table></div><small>These are visible movements. Webcam geometry cannot establish muscle activation, mood or comprehension.</small></details>`
}
function storagePage(){
 const s=state.storage;
 stage.innerHTML=intro('Local storage','The SQLite journal keeps the library on this computer. Each sync updates the JSON files and the local PostgreSQL copy.',btn('Sync now','synchronize','primary'))+
 `<dl class="metrics">${stat('Trial files',fmt(s.files),'One JSON file per trial')}
 ${stat('PostgreSQL trials',fmt(s.trials),'Includes rejected trials')}
 ${stat('Saccades',fmt(s.saccades),'Stored movement estimates')}
 ${stat('Face summaries',fmt(s.faces),'Relative measurements')}</dl>
 ${s.error?`<p class="callout warm">${safe(s.error)} ${safe(s.reason)}</p>`:''}
 <div class="split gap"><section><div class="row"><h2>Local files</h2>${tag('On this computer')}</div>
 <p class="mono">EyeTrack / local_data</p>${row('Library and ratings','eyetrack.sqlite3')}${row('Trial exports','traces/*.json')}${row('Simulation','seed-1.json')}
 <small>Trial data can be sensitive. The files are unencrypted. Studio stores no face video. Removing a trial from History removes its unchanged export and database copy on the next successful sync.</small></section>
 <section><div class="row"><h2>PostgreSQL</h2>${tag(s.postgres?'Synced':s.requested?'Pending':'Disabled',s.postgres?'':'warn')}</div>
 <p class="mono">${s.postgres?'127.0.0.1:'+s.port+' / eyetrack':'Start with Start-EyeTrack.cmd to enable'}</p>
 ${row('Signals and face summaries','studio.trials')}${row('Time, angle and speed','studio.saccades')}${row('Seed 1','studio.demonstrations')}
 <small>Separate local database. The app manages its password for this Windows account. The simulation never enters the training library.</small></section></div>
 <section class="gap"><h2>Does facial movement help?</h2><p>Compare correct calls on the same blind trials where both methods could run. Unknown calls count as misses.</p>
 <div class="scroll"><table><thead><tr><th>Task</th><th>Face training trials</th><th>Paired tests</th><th>Gaze</th><th>Gaze + face</th></tr></thead><tbody>
 ${['letter','passage'].map(k=>{const m=state[k];return `<tr><td>${k==='letter'?'Alphabet':'Passages'}</td><td>${Object.values(m.stats).reduce((n,r)=>n+r.facial,0)}</td><td>${m.paired}</td><td>${pct(m.paired_gaze,m.paired)}</td><td>${pct(m.paired_face,m.paired)}</td></tr>`}).join('')}</tbody></table></div>
 <small>Enable facial movement during training and test. This exploratory comparison needs two usable face summaries per candidate, clear movement at test time and an accepted gaze prediction. It excludes other trials.</small></section>`
}
