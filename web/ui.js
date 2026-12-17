'use strict';
const $=id=>document.getElementById(id), stage=$('stage'), modal=$('modal');
const token=document.querySelector('meta[name=session]').content;
let state, tab='passage', active='A', modelView={},selected=new Set(), seen=new Set(), busy=false, timer, chartEntry, pageNum=0;
const title={optics:'Eye reflections',bench:'Research benchmark',motion:'Unknown text',seed:'Seed 1 decoder',storage:'Local storage',passage:'Passage decoder',letter:'Alphabet signatures',geometry:'3D studio',history:'Session history',timing:'Timing & mood'};
const safe=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tag=(s,k='')=>`<span class="tag ${k}">${safe(s)}</span>`;
const btn=(s,a,c='',off=false)=>`<button data-act="${a}" class="${c}" ${off?'disabled':''}>${s}</button>`;
const row=(a,b)=>`<div class="line"><span>${a}</span><b>${b}</b></div>`;
const stat=(k,v,t)=>`<div><dt>${k}</dt><dd>${v}</dd><span>${t}</span></div>`;
const fmt=v=>v==null?'—':Number(v).toLocaleString('en-US',{maximumFractionDigits:1});
const pct=(a,b)=>b?fmt(a*100/b)+'%':'—';
const when=t=>new Date(t).toLocaleString(undefined,{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
const text=s=>safe(s).replaceAll('|','<br>');
const short=s=>safe(s).replaceAll('|',' / ');
const mini=(k,v)=>`<div><span class="note">${k}</span><strong>${v}</strong></div>`;
async function api(action,p={}){
 const r=await fetch('/api/'+action,{method:'POST',headers:{'X-EyeTrack':token,'Content-Type':'application/json'},body:JSON.stringify(p)});
 const data=await r.json();if(!r.ok)throw Error(data.error||'Reopen the local app.');return data
}
function toast(s){$('toast').textContent=s;$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,5400)}
function failure(e){if(modal.open && $('error'))$('error').textContent=e.message;else toast(e.message)}
function dialog(name,html,actions=''){
 modal.innerHTML=`<div class="row"><h2>${name}</h2>${btn('×','close','circle')}</div><div class="gap">${html}</div><div class="error" id="error"></div><div class="actions">${actions}</div>`;
 if(!modal.open)modal.showModal()
}
function nameOf(t,k){return k==null?'Unknown':short(state[t].labels[k]||k)}
function intro(name,sub,actions=''){return `<div class="heading"><div><h1>${name}</h1><p>${sub}</p></div><div class="actions">${actions}</div></div>`}
function metrics(m,isLetter){
 return `<dl class="metrics">${stat(isLetter?'Letters ready':'Passages ready',m.ready+' / '+Object.keys(m.labels).length,'Two readings per target')}
 ${stat('Training examples',m.examples,'Usable trials in memory')}
 ${stat('Blind top choice',pct(m.top1,m.valid),m.valid?m.top1+' of '+m.valid+' valid · chance '+pct(m.chance,1):isLetter?'Chance level 3.85%':'No blind tests yet')}
 ${stat('Accepted matches',m.called+' / '+m.valid,m.valid?m.correct+' correct · '+(m.total-m.valid)+' rejected trials':'Uncertain calls stay unknown')}</dl>`
}
function leftPanel(m,letter){
 const letters=Object.keys(m.labels);
 let content=letter?`<div class="letters">${letters.map(c=>`<button data-act="pick:${c}" class="${active===c?'focus ':''}${m.stats[c].n>=2?'ok':m.stats[c].n?'partial':''}" title="${c} · ${m.stats[c].n} usable trials">${c}<sup>${m.stats[c].n||''}</sup></button>`).join('')}</div>
 <div class="row"><h2>Letter ${active}</h2>${tag(m.stats[active].n+' trials · '+m.stats[active].facial+' with face','muted')}</div>
 ${m.stats[active].n?'<p class="note">Median ± median absolute deviation</p>'+state.fields.map(([key,name,unit])=>{const v=m.stats[active].profile[key];return row(name,fmt(v[0])+' ± '+fmt(v[1])+' '+unit)}).join(''):'<p class="note">Start training to build this signature. Each round prioritizes letters with the fewest recordings.</p>'}`:
 `<p class="note">Select up to five passages for training. Each appears twice in random order.</p>
 ${letters.map(id=>`<label class="passage"><div class="row"><input type="checkbox" value="${id}" class="pick" ${selected.has(id)?'checked':''} aria-label="Select ${short(m.labels[id])}">${tag(m.stats[id].n+' readings · '+m.stats[id].facial+' with face',m.stats[id].n>=2?'':'muted')}</div><span>${text(m.labels[id])}</span></label>`).join('')}
 <div class="gap">${btn('+ Add passage','add','ghost')}</div>`;
 return `<div class="stack"><section><div class="row"><h2>${letter?'A–Z library':'Passage library'}</h2>${tag(letters.length+' targets','muted')}</div>${content}</section>
 <section><h2>Decode a recording</h2><p class="note">${letter?'Use a single timed letter trial with a return movement.':'Use a fresh reading from a gaze CSV, without showing the classifier the text.'}</p><div class="gap">${btn('Import gaze CSV','import')}</div></section>
 <section><h2>Study context</h2><p class="note">${letter?'In a nine-person study, median reaction time was 216 ms for simultaneous targets, 180 ms with a gap and 240 ms with overlap. Timing depends on the task. <a href="https://pubmed.ncbi.nlm.nih.gov/10793544/" target="_blank" rel="noreferrer">Matsuzaki et al.</a>':'In ordinary alphabetic reading, fixations average about 200–250 ms and saccades span 7–9 character spaces. These large test layouts differ. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2906818/" target="_blank" rel="noreferrer">Rayner</a>'}</p></section></div>`
}
function plot(s,letter){
 const pts=letter?s.path.map(p=>p.slice(1)):s.path, back=s.reconstruction.map(p=>p.slice(1));
 const dot=(x,y,r,fill)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
 function path(a,color,dashed=false){
 const vals=a.map(([x,y],i)=>[letter?40+702*i/(a.length-1):40+.585*x,letter?206-.158*y-.026*x:23+.25*y]);
 if(letter) vals.forEach((v,i)=>v[1]=208-.151*a[i][0]);
 return `<polyline fill="none" stroke="${color}" stroke-width="${dashed?2.6:3.4}" stroke-linecap="round" stroke-linejoin="round" ${dashed?'stroke-dasharray="6 5"':''} points="${vals.map(v=>v.join(',')).join(' ')}"/>`
 }
 const label=(x,y,v)=>`<text x="${x}" y="${y}" font-size="13" fill="#52696b">${v}</text>`;
 let grid=[0,1,2,3,4].map(k=>`<path d="M40 ${23+45*k}H742 M${40+k*175.5} 23V203" stroke="#dfeae8" stroke-dasharray="4 5"/>`).join('');
 const marks=letter?[0,950].map((v,i)=>{let x=40+(400+v)/2150*702;return `<path d="M${x} 20V205" stroke="#91a4a0"/>`+label(x+5,17,i?'Return':'Cue')}).join(''):
 (s.events||[]).map(e=>dot(40+e.x*.585,23+e.y*.25,4.5,'#036b61')).join('');
 return `<div class="plot"><div class="row"><div class="note"><span class="dot"></span>${letter?'Horizontal gaze':'Measured path'} &nbsp;&nbsp; <span class="dot amber"></span>Decoded</div><small>${letter?'Position over time':'Screen coordinates'}</small></div>
 <svg viewBox="0 0 778 237" aria-label="Original and reconstructed gaze"><rect x="40" y="23" width="702" height="180" rx="5" fill="#f5f9f7"/>${grid}${path(pts,'#007869')}${path(back,'#cd7830',true)}${marks}
 ${label(35,226,letter?'−400 ms':'0 px')}${label(676,226,letter?'1,750 ms':'1,200 px')}</svg></div>`
}
function spectrum(s){
 const a=s.heat,max=Math.max(1,...a.flat()),cols=a[0].length;
 let pixels='';
 a.forEach((v,i)=>v.forEach((f,j)=>{
 if(f){let n=f/max;pixels+=`<rect x="${54+702*j/cols}" y="${9+(8-i%9)*7.2+(i>=9?78:0)}" width="${702/cols-.4}" height="6.9" rx=".7" fill="${n>.8?'#ffce82':n>.6?'#73f0c0':'#36afc0'}" opacity="${.25+.75*n}"/>`}
 }));
 const code=s.matrix, nnz=code.indices.length;
 return `<div class="heat"><div class="row"><b>Velocity spectrogram</b><span class="note">${code.shape.join(' × ')} · ${pct(nnz,a.length*cols)} retained</span></div>
 <svg viewBox="0 0 778 163"><g fill="#193d49"><rect x="54" y="9" width="702" height="65"/><rect x="54" y="87" width="702" height="65"/></g>${pixels}
 <g fill="#cae3de" font-size="12"><text x="0" y="20">15 Hz</text><text x="0" y="72">X · 0</text><text x="0" y="98">15 Hz</text><text x="0" y="149">Y · 0</text></g></svg>
 <div class="row"><span class="note">Time → &nbsp; · &nbsp; Log magnitude · 30 Hz grid</span><span class="note">${fmt(s.rmse_px)} px original 30 Hz RMSE</span></div></div>
 <div class="row"><small>Short-time Fourier transform · phase retained</small>${btn('Save matrix ↓','matrix','ghost')}</div>`
}
function rankings(d){
 const r=d.result;
 if(!r)return '';
 const letter=d.task==='letter';
 const top=r.ranking.slice(0,letter?5:3);
 const name=id=>id==null?'Unknown':short(d.names[id]||id);
 return `<div class="rule"></div><div class="row"><h2>${letter?'Letter candidates':'Candidate passages'}</h2>${tag(r.baseline?'Augmented pilot':r.choice===null?'Unknown':'Closest match',r.choice===null?'warn':'')}</div>
 <p>${r.reason?safe(r.reason):'<b>'+name(r.choice)+'</b>'}</p>
 <small>Lower distance indicates a closer match. ${r.inference_us!=null?'Scoring took '+fmt(r.inference_us)+' µs.':''} ${d.answer!=null?'Shown target · '+name(d.answer):''}</small>
 ${top.map((v,i)=>`<details ${i===0&&!letter?'open':''}><summary>${i+1}. ${name(v.id)} &nbsp; · &nbsp; ${v.distance.toFixed(3)}</summary>
 ${v.alignment?`<div class="callout gap"><h3>Possible landing sequence</h3>
 <small>Local argmax · nearest position on each fixation</small><p class="mono">${safe(v.alignment.local||'—')}</p>
 <small>Viterbi argmax · best joint path</small><p class="mono">${safe(v.alignment.sequences[0]||'No stable landings')}</p><p class="note">Other paths · ${v.alignment.sequences.slice(1).map(safe).join(' / ')||'None'}</p>
 <div class="rule"></div><h3>Position evidence on this candidate</h3><p class="mono">${text(v.alignment.mask||'No evidence')}</p><small>Dots mark skipped or ambiguous positions. This alignment assumes the candidate text.</small></div>`:'<p class="note">Distance to the learned signature. This score is not a probability.</p>'}</details>`).join('')}
 <small>${letter?'Scores compare all 26 learned templates.':'The library supplies the words. Eye movements alone cannot establish which words were recognized.'}</small>`
}
function signalPanel(d){
 if(!d)return '';
 chartEntry=d;
 const s=d.signal, letter=d.task==='letter',demo=d.mode==='demo',ev=s?.events||[], jumps=ev.filter(e=>e.jump!==null);
 const badge=demo?tag('Synthetic example','warn'):tag(d.mode==='train'?'Training trial':d.mode==='test'?'Blind trial':'File prediction');
 let body='';
 if(s){
 const features=letter?`<div class="mini">${mini('Latency estimate',fmt(s.latency_us)+' µs')}${mini('Inter-saccadic',fmt(s.features.interval)+' ms')}${mini('Mean speed',fmt(s.features.velocity)+' px/s')}</div>
 <small>One frame near onset spans ${fmt(s.sample_gap_us)} µs. Microsecond timestamps do not establish microsecond accuracy.</small>
 <details><summary>Show all 13 features</summary>${state.fields.map(([k,n,u])=>row(n,fmt(s.features[k])+' '+u)).join('')}</details>`:
 `<div class="mini">${mini('Stable fixations',ev.length)}${mini('Line returns',ev.filter(e=>e.kind==='return').length)}${mini('Mean jump',jumps.length?fmt(jumps.reduce((a,x)=>a+x.jump,0)/jumps.length)+' px':'—')}</div>
 <details><summary>Inspect jump angles, speed and letter candidates</summary><div class="scroll"><table><thead><tr><th>Start</th><th>Held</th><th>Jump</th><th>Angle</th><th>px/s</th><th>Letters</th></tr></thead><tbody>
 ${ev.map((e,i)=>`<tr><td>${fmt(e.t)}</td><td>${fmt(e.duration)} ms</td><td>${fmt(e.jump)}</td><td>${e.angle==null?'—':fmt(e.angle)+'°'}</td><td>${fmt(e.velocity)}</td><td>${safe(d.result?.ranking?.[0]?.alignment?.candidates?.[i]?.join(' ')||'—')}</td></tr>`).join('')}</tbody></table></div><small>Times in ms. Speed is displacement divided by the sampled gap, not peak eye velocity. Letters assume the top passage.</small></details>`;
 const decision=d.result?'<div class="callout gap"><h3>'+(demo?'Example prediction':d.result.choice==null?'Prediction withheld':'Predicted '+d.task)+'</h3><div class="mono">'+(d.result.choice==null?'Unknown':text(d.names[d.result.choice]))+'</div>'+(d.result.reason?'<small>'+safe(d.result.reason)+'</small>':'')+'</div>':'';
 const closest=d.result?.baseline?`<div class="mini">${mini('Augmented guess',safe(d.result.ranking[0].id))}${mini('Originals only',safe(d.result.baseline))}${mini('Letter shown',safe(d.answer))}</div>`:d.result&&d.result.choice==null&&d.result.ranking.length?'<div class="callout warm gap"><h3>Best guess · low confidence</h3>'+text(d.names[d.result.ranking[0].id])+'<small>The closest candidate failed the acceptance rule. It remains withheld in the accuracy report.</small></div>':'';
 body=decision+closest+(!letter&&d.id?construction(d)+btn('Try zero-shot infilling','revisit:'+d.id,'gap'):'')+plot(s,letter)+'<small>Decoded at 120 Hz from the 30 Hz encoded grid. Added points are estimates and do not affect classifier timing or evidence.</small>'+spectrum(s)+features+facePanel(d)+extraPanel(d)+rankings(d);
 }else body=`<p class="callout warm gap">${safe(d.error||'No usable signal.')}</p>`;
 return `<section><div class="row"><h2>${letter?'Outward and return movement':'Gaze reconstruction'}</h2>${badge}</div>
 <small>${demo?'Simulated motion only. This example is never used for training.':when(d.happened)+(d.answer&&d.mode==='train'?' · '+short(d.names[d.answer]):'')} ${s?' · '+fmt(s.fps)+' fps · '+pct(s.coverage,1)+' tracked':''}</small>${body}</section>`
}

function timing(){
 const all=state.notes,n=all[0],cmp=state.comparison;
 const us=v=>v==null?'—':fmt(v/1000)+' ms';
 const change=(k,unit='ms')=>{const c=cmp[k];return c?(c.delta>0?'+':'')+fmt(unit==='ms'?c.delta/1000:c.delta)+' '+unit+' vs '+c.n+' earlier sessions':'Building personal baseline'};
 const rating=v=>v?String(v)+'/5':'Skipped';
 let html=intro('Timing & mood','Your own timing, response accuracy and optional check-ins.',btn('How it works','help'));
 if(n){
 html+=`<dl class="metrics">${stat('Eye response',us(n.latency_us),change('latency_us'))}${stat('Key response',us(n.reaction_us),change('reaction_us'))}
 ${stat('Recognition',n.probes.length?n.correct+' / '+n.probes.length:'—',change('accuracy','points'))}${stat('Response spread',us(n.reaction_mad_us),change('reaction_mad_us'))}</dl>
 <section><div class="row"><h2>Most recent session</h2>${tag(when(n.happened))}</div><div class="mini">${mini('Mood · self-report',rating(n.rating))}${mini('Activation · self-report',rating(n.energy))}${mini('Missed keys',n.probes.length?n.missed:'—')}</div>
 ${n.probes.length?`<div class="scroll"><table><tr><th>Letter check</th><th>Response</th><th>Software time</th></tr>${n.probes.map((p,i)=>`<tr><td>Trial ${i+1}</td><td>${p.correct?'Correct':p.rt_us==null?'Missed':'Incorrect'}</td><td>${p.rt_us?fmt(p.rt_us)+' µs':'—'}</td></tr>`).join('')}</table></div>`:''}
 <p class="note">${n.n?fmt(n.n)+' accepted eye movements. Median frame interval '+fmt(n.frame_us)+' µs. Eye latency spread '+us(n.latency_mad_us)+'. ':''}Keyboard time includes display, perception, decision and hand movement. Spread is the median absolute deviation. A faster response can come at the expense of accuracy.</p></section>
 <section class="gap"><h2>Session comparisons</h2><p>Read each row alongside the mood and activation ratings you supplied.</p>
 <div class="scroll"><table><tr><th>Session</th><th>Task</th><th>Mood</th><th>Activation</th><th>Eye latency</th><th>Key time</th><th>Correct</th><th></th></tr>
 ${all.map(a=>`<tr><td>${when(a.happened)}</td><td>${a.task}</td><td>${rating(a.rating)}</td><td>${rating(a.energy)}</td><td>${us(a.latency_us)}</td><td>${us(a.reaction_us)}</td><td>${a.probes.length?a.correct+'/'+a.probes.length:'—'}</td><td>${btn('Remove note','note:'+a.batch,'ghost')}</td></tr>`).join('')}</table></div></section>`
 }else html+=`<section><h2>Start with a personal baseline</h2><p>Begin a training session and leave the six-letter keyboard check selected. You may also rate your mood and activation before starting. Results appear here after each session.</p><div class="gap">${btn('Go to alphabet','goto:letter','primary')}</div></section>`;
 return html+`<section class="gap"><h2>Why these measures stay separate</h2>
 <p>Personal comparisons use at least three earlier sessions of the same task. Eye timing needs at least eight valid movements and similar frame rates. Correct key timing needs at least four hits. These are exploratory rules. Six responses cannot diagnose attention, mood or fatigue.</p>
 <p>${link('https://pubmed.ncbi.nlm.nih.gov/10353204/','Russell & Barrett')} distinguish pleasantness from activation. ${link('https://pubmed.ncbi.nlm.nih.gov/16268380/','A sleep-loss experiment')} found different effects across saccade tasks. A latency change alone cannot tell us how someone feels. ${link('https://pubmed.ncbi.nlm.nih.gov/33005482/','Timing research')} also shows why hardware delays matter.</p>
 <p>${link('https://pubmed.ncbi.nlm.nih.gov/11330205/','Vigilance research')} motivates tracking variability. This brief task is not a validated vigilance test. ${link('https://pmc.ncbi.nlm.nih.gov/articles/PMC7575468/','Response time and accuracy')} should be interpreted together.</p></section>`
}
function link(h,n){return `<a href="${h}" target="_blank" rel="noreferrer">${n}</a>`}
function history(){
 const rows=state.history, count=Math.max(1,Math.ceil(rows.length/25));
 pageNum=Math.min(pageNum,count-1);
 return intro('Session history','Only local trials appear here. Select a trial to inspect its signal and predictions.')+
 `<section><div class="row"><h2>${rows.length} saved trials</h2><div class="actions">${btn('Previous','prev','',!pageNum)} ${pageNum+1} / ${count} ${btn('Next','next','',pageNum+1>=count)}</div></div>
 ${rows.length?`<div class="scroll"><table><tr><th>Date</th><th>Type</th><th>Target</th><th>Result</th><th>Scoring</th><th></th></tr>
 ${rows.slice(pageNum*25,pageNum*25+25).map(r=>`<tr><td>${when(r.happened)}</td><td>${r.task} · ${r.mode}</td><td>${r.label?nameOf(r.task,r.label):'Unlabeled'}</td>
 <td>${r.error?tag('Rejected','warn'):r.mode==='train'?tag('Learned'):r.pilot?tag('Augmented · '+r.top,r.top===r.label?'':'warn'):nameOf(r.task,r.choice)}</td>
 <td>${r.time!=null?fmt(r.time*1000)+' µs':'—'}</td>
 <td>${btn('Open','view:'+r.id,'ghost')} ${btn('Forget','forget:'+r.id,'ghost danger')}</td></tr>`).join('')}</table></div>`:'<p class="empty">No saved trials yet. Synthetic examples stay separate from this history.</p>'}</section>`
}
function pilotPanel(p){
 if(!p.ready)return '';
 return `<section style="margin-bottom:18px">
 <div class="row"><h2>Augmented blind test</h2>${btn(p.attempts?'Continue test':'Start augmented test','pilot','primary')}</div>
 <p>${p.parents} real recordings · ${p.generated==null?'up to '+p.per_source+' variations per recording':p.generated+' training variations'} · ${p.pending.length} letters left this round</p>
 <div class="mini">${mini('Fresh webcam trials',p.valid+' / '+p.attempts+' usable')}${mini('Augmented top choice',p.valid?p.top+' / '+p.valid+' · '+pct(p.top,p.valid):'Awaiting test')}${mini('Originals only',p.valid?p.baseline+' / '+p.valid+' · '+pct(p.baseline,p.valid):'Awaiting test')}</div>
 ${p.valid?`<small>Augmentation gained ${p.wins} correct guesses and lost ${p.losses}. The true letter ranked in the top three on ${p.top3} of ${p.valid} trials. See History for each comparison.</small>`:''}
 <small>Both models rank all 26 letters on the same fresh recordings. Chance is 3.85%. Synthetic variations stay out of these scores. Only results for the current training set are shown.</small>
 </section><h3 style="margin-bottom:10px">Standard model · two real examples per letter</h3>`
}
function render(){
 $('place').textContent=title[tab];
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));
 if(tab==='optics'){stage.innerHTML=optPage();return}
 if(tab==='blind'){stage.innerHTML=blindPage();return}
 if(tab==='bench'){stage.innerHTML=benchPage();return}
 if(tab==='seed'){seedPage();return}
 if(tab==='motion'){motionPage();return}
 if(tab==='storage'){storagePage();return}
 if(tab==='geometry'){geometryPage();return}
 if(tab==='timing'){stage.innerHTML=timing();return}
 if(tab==='history'){stage.innerHTML=history();return}
 let m=state[tab],letter=tab==='letter',ready=m.ready>=(letter?26:2);
 let status=ready?'Ready for a fresh blind test. Training and test trials are kept separate.':letter?'Train two usable examples of each letter to unlock a 26-way blind test.':'Train at least two passages twice each to unlock a blind test.';
 let top=intro(title[tab],letter?'Compare 13 timing and movement features with a sparse velocity spectrum.':'Match a gaze recording to passages learned on this computer.',
 btn('Blind test','test','',!ready)+btn(letter?'Train letters':'Train selected','train','primary'));
 stage.innerHTML=top+(letter?pilotPanel(state.pilot):'')+metrics(m,letter)+`<div class="grid">${leftPanel(m,letter)}<div class="stack">
 <div class="callout">${status} ${modelView[tab]?.mode!=='demo'?btn('View example','demo','ghost'):''}</div>
 ${signalPanel(modelView[tab])}</div></div>`;
}
async function switchTab(t){
 tab=t;window.scrollTo(0,0);
 if(t==='optics'&&!opticSample)opticSample=await api('optics');
 if(t==='blind'){blindStudy=await api('blind');blindIndex=0}
 if(t==='bench'&&!bench)bench=await api('benchmark');
 if(t==='seed'&&!seedDemo)seedDemo=await api('seed');
 if(t==='motion')await loadMotion();
 if(['letter','passage'].includes(t)&&!modelView[t]){
   const last=state.history.find(a=>a.task===t&&!a.error);
   modelView[t]=last?await api('trial',{id:last.id}):await api('demo',{task:t});
 }
 render()
}
async function refresh(){
 state=await api('state');
 if(!seen.size)Object.keys(state.passage.labels).slice(0,2).forEach(k=>selected.add(k));
 seen=new Set(Object.keys(state.passage.labels))
}
function setup(mode){
 const letter=tab==='letter',train=mode==='train';
 if(!letter&&train&&(!selected.size||selected.size>5))throw Error('Select one to five passages.');
 const rating=(id,label,lo,hi)=>`<label>${label}<select id="${id}"><option value="">Skip</option><option value="1">1 · ${lo}</option><option value="2">2</option><option value="3">3 · Neutral</option><option value="4">4</option><option value="5">5 · ${hi}</option></select></label>`;
 const desc=letter?'Follow the left dot to the large letter and back. The order is randomized. A full round takes about 75 seconds.':train?'Read each selected passage twice, in a shuffled order. Each passage stays on screen for six seconds.':'Read a randomly chosen learned passage. The primary classifier receives only gaze times and coordinates.';
 dialog(train?'Training session':'Blind test',`<p>${desc}</p><p>Use one reader, steady lighting and a stationary camera. Press Space in the preview to begin. Esc cancels.</p>
 <label>Camera<select id="device">${[0,1,2,3,4,5].map(i=>`<option>${i}</option>`).join('')}</select></label>
 ${letter&&train?'<label><input type="checkbox" id="quick"> Short round · three letters to check tracking</label>':''}
 ${opticOption()}
 <label><input type="checkbox" id="facial" checked> Include facial movement alongside gaze</label>
 <small>Locally saves relative tilt, brow, eyelid and mouth changes. No images or landmark mesh. A separate combined score needs two face-enabled examples per candidate. You can uncheck this for gaze alone.</small>
 <div class="split">${rating('rating','Mood · optional','Unpleasant','Pleasant')}${rating('energy','Activation · optional','Low','High')}</div>
 <label><input type="checkbox" id="probe" checked> Add a six-letter keyboard check (16 seconds)</label>
 <p class="note">At the end, type the six letters as they appear. Only accuracy and timing are saved. These responses and ratings never enter the classifier.</p>
 <div class="callout gap">Use with the reader’s consent. The app stores gaze signatures, predictions and optional ratings locally. No face video is saved.</div>`,btn('Cancel','close')+btn('Open webcam','launch:'+mode,'primary'))
}
function upload(){
 dialog('Decode a gaze CSV',`<p>Import one recording with numeric <b>ms, x, y</b> columns on the 1200 × 720 stimulus. Tracking gaps may be blank. The model gets no text.</p>
 <p>${tab==='letter'?'Use a single left-to-right letter trial. Times run from −400 ms through 1,750 ms relative to the cue. Return dot at 950 ms.':'Choose a 1.8–30 second trace or a previous EyeTrack samples.csv. Only rows in the reading phase are used.'}</p>
 <label>Gaze file<input id="csv" type="file" accept=".csv"></label><small>Requires a trained library. This saves a new prediction and does not update training.</small>`,btn('Cancel','close')+btn('Run inference','decode','primary'))
}
function help(){
 dialog('How EyeTrack works',`<h3>1 · Teach it your gaze patterns</h3><p>Select different passages and choose Train selected, or collect two rounds of A–Z examples. Keep your head steady. For an honest test, include passages with similar layouts.</p>
 <h3 class="gap">2 · Test on a fresh recording</h3><p>The app encodes horizontal and vertical motion as a sparse time–frequency matrix. A decoder uses it with angle, distance, speed and timing. The answer key is withheld until scoring. Blue-green tracks and amber reconstructions show encoding loss.</p>
 <h3 class="gap">3 · Interpret the evidence</h3><p>Blind top choice counts the nearest answer even when a prediction is withheld. Accepted matches exclude ambiguous calls. A match can reflect line layout or reading habits. Arbitrary unseen paragraphs and mental states cannot be recovered reliably from these measurements.</p>
 <p>See the research notes in the project folder. ${link('https://doi.org/10.1016/0025-5564(75)90075-9','Saccade size and velocity')} are related. ${link('https://pubmed.ncbi.nlm.nih.gov/33828659/','Sampling rate')} limits detection. ${link('https://pubmed.ncbi.nlm.nih.gov/31056528/','Camera latency research')} uses repeated measurements and independent validation.</p>
 <p class="note">Open History to forget a trial or Timing &amp; mood to remove optional check-ins. Start-Webcam.cmd still launches the original position test.</p>`,btn('Got it','close','primary'))
}
function progress(job){
 busy=job.active;
 if(!busy)return;
 dialog('Webcam session',`<p>${safe(job.phase)} · ${job.percent}%</p><progress value="${job.percent}" max="100"></progress>
 <p>${job.tracking!=null?'Recent tracking coverage '+job.tracking+'%. ':''}The reading window opens separately. Press Space there to start, or Esc to cancel.</p>`)
}
async function poll(){
 try{
 const job=await api('status');
 if(job.active){progress(job)}
 else if(busy){
  busy=false;modal.close();
  if(job.blind){
   await refresh();await switchTab('blind');
   const n=blindStudy.n;
   dialog(job.error?'Camera session ended':n===100?'Study complete':job.finished?'Block complete':'Study paused',
    `<p>${safe(job.error||'')} ${n} of 100 readings saved. ${n===100?'Your predictions and scores are ready to review.':'Resume from the next unfinished reading when ready.'}</p>`,btn('Close','close','primary'))
  }
  else if(job.error)dialog('Session ended',`<p>${safe(job.error)}</p>`,btn('Close','close'));
  else if(job.optical){opticSample=job.optical;await switchTab('optics')}
  else if(job.motion_id){motionId=job.motion_id;await refresh();await switchTab('motion')}
  else if(job.ids){
   await refresh();
   const batch=state.history.filter(r=>job.ids.includes(r.id)),valid=batch.filter(r=>!r.error);
   const t=batch[0].task;
   modelView[t]=await api('trial',{id:(valid[0]||batch[0]).id});
   await switchTab(t);
   if(job.pilot){
    dialog('Augmented test saved',`<p>${valid.length} of ${batch.length} recordings passed tracking checks.</p>
    ${valid.length?`<p>Augmented · ${valid.filter(r=>r.top===r.label).length} correct. Originals only · ${valid.filter(r=>r.baseline===r.label).length} correct.</p>`:''}
    <small>${batch.length-valid.length} rejected. Only usable attempts count. Unfinished letters take priority next time.</small>`,btn('View results','close','primary'))
   }else dialog('Session saved',`<p>${valid.length} of ${batch.length} trials had usable gaze. ${batch.length-valid.length} rejected.</p>
   ${batch[0].mode==='test'?'<p>'+valid.filter(r=>r.choice===r.label).length+' correct accepted predictions. See History for every result.</p>':''}
   <p class="note">${safe(batch.find(r=>r.error)?.error||'Open Timing & mood for your check-in and response times.')}</p>`,btn('View results','close','primary'))
  }
 }
 $('online').innerHTML=state.storage?.error?'Sync pending · see Storage':'<b></b>On this computer'
 }catch(e){$('online').textContent='Disconnected · reopen EyeTrack'}
 setTimeout(poll,busy?900:5500)
}

async function action(a,id){
 if(a==='pilot'){
  const count=state.pilot.pending.length;
  return dialog('Augmented A–Z test',`<p>Follow each dot. Look at the letter on the right and return to the dot on the left. Rest briefly between groups of three.</p>
  <label>Session length<select id="pilotLimit">${[3,6].filter(n=>n<count).map(n=>`<option value="${n}">${n} letters</option>`).join('')}<option value="26">All remaining · ${count} letters</option></select></label>
  <label>Camera<select id="pilotDevice">${[0,1,2,3,4,5].map(n=>`<option>${n}</option>`).join('')}</select></label>
  <small>Press Space in the preview to start. Esc cancels this session. Results stay local. Only gaze is used. No face video is saved.</small>`,btn('Cancel','close')+btn('Open webcam','pilotStart','primary'))
 }
 if(a==='pilotStart')return progress(await api('start',{task:'pilot',device:+$('pilotDevice').value,limit:+$('pilotLimit').value}));
 if(a.startsWith('blind'))return blindAction(a,id);
 if(a.startsWith('opt'))return optAction(a);
 if(a.startsWith('motion')||a==='revisit')return motionAction(a,id);
 if(a==='synchronize'){await api('sync');await refresh();render();return}
 if(a==='seed3d'){sourceId='seed';shapeMode='time';meshRate=seedRate();meshLegacy=demoChoice==='legacy';return switchTab('geometry')}
 if(['obj','orient','preset','newpath','remove','science','front','side'].includes(a))return shapeAction(a);
 if(a==='close'){if(!busy)modal.close();return}
 if(a==='goto')return switchTab(id);
 if(a==='help')return help();
 if(a==='pick'){active=id;const item=state.history.find(r=>r.task==='letter'&&r.mode==='train'&&!r.error&&r.label===id);
 modelView.letter=item?await api('trial',{id:item.id}):await api('demo',{task:'letter'});render();return}
 if(a==='prev'||a==='next'){pageNum+=a==='prev'?-1:1;render();return}
 if(a==='view'){const d=await api('trial',{id:Number(id)});modelView[d.task]=d;if(d.task==='letter'&&d.answer)active=d.answer;return switchTab(d.task)}
 if(a==='demo'){modelView[tab]=await api('demo',{task:tab});render();return}
 if(a==='add')return dialog('Add a passage','<label>Up to three lines, 24 English letters or spaces each<textarea id="body" placeholder="A quiet river&#10;flows into the sea"></textarea></label><p>Use a line break to start a new row. No punctuation.</p>',btn('Cancel','close')+btn('Save passage','save','primary'));
 if(a==='save'){const n=await api('passage',{text:$('body').value});selected.add(n.id);await refresh();modal.close();render();return}
 if(a==='train'||a==='test')return setup(a);
 if(a==='launch'){
  const job=await api('start',{task:tab,mode:id,selected:[...selected],rating:Number($('rating').value)||null,energy:Number($('energy').value)||null,probe:$('probe').checked,facial:$('facial').checked,optics:$('optics').checked,quick:!!$('quick')?.checked,device:Number($('device').value)});
  progress(job);return
 }
 if(a==='import')return upload();
 if(a==='decode'){
  const file=$('csv').files[0];if(!file||file.size>3000000)throw Error('Choose a CSV smaller than 3 MB.');
  const r=await api('infer',{task:tab,csv:await file.text()});modal.close();await refresh();return action('view',r.id)
 }
 if(a==='forget'||a==='note')return dialog(a==='note'?'Remove check-in?':'Forget trial?',a==='note'?'This removes this block’s check-in and keyboard responses. Training trials stay in memory.':'This removes the gaze path and trial from local storage and future training. Earlier predictions remain as recorded.',btn('Cancel','close')+btn('Remove',(a==='note'?'delnote:':'delete:')+id,'danger'));
 if(a==='delete'||a==='delnote'){
  await api(a==='delete'?'forget':'clear_note',a==='delete'?{id:Number(id)}:{batch:id});modal.close();modelView={};sourceId=null;shape=null;await refresh();render();return
 }
 if(a==='matrix'){
  const blob=new Blob([JSON.stringify(chartEntry.signal.matrix)],{type:'application/json'});
  const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='eyetrack-'+(chartEntry.id||'synthetic')+'.matrix.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
 }
}
document.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b||b.disabled)return;
 if(b.dataset.tab)switchTab(b.dataset.tab).catch(failure);
 else if(b.dataset.act){b.disabled=true;action(...b.dataset.act.split(':')).catch(failure).finally(()=>b.disabled=false)}
});
document.addEventListener('change',e=>{if(e.target.classList.contains('pick')){if(e.target.checked)selected.add(e.target.value);else selected.delete(e.target.value)}});
modal.addEventListener('cancel',e=>{if(busy)e.preventDefault()});
window.addEventListener('DOMContentLoaded',async()=>{try{await refresh();await switchTab(Object.hasOwn(title,location.hash.slice(1))?location.hash.slice(1):'passage');poll()}catch(e){stage.textContent=e.message}});
