'use strict';
title.blind='Blind study';
let blindStudy,blindIndex=0;
function blindMap(s){
 const block=Math.floor(s.n/10);
 return `<section class="study-map"><div class="row"><h2>Reading schedule</h2>${tag(s.n?'In progress':'Ready to start')}</div>
 <p class="note">Each row is one block. Every passage appears once per block in a different layout.</p>
 <div class="study-rows">${Array.from({length:10},(_,i)=>{
  const count=Math.min(10,Math.max(0,s.n-10*i));
  return `<div class="study-row ${i===block?'current':''}"><b>${String(i+1).padStart(2,'0')}</b>${Array.from({length:10},(_,j)=>{
   const n=10*i+j,cl=n<s.n?'saved':n===s.n?'next':'';
   return `<span class="${cl}" title="Reading ${n+1} · ${cl||'Upcoming'}">${n===s.n?'●':''}</span>`
  }).join('')}<small>${count===10?'Done':i===block?count+' / 10':'—'}</small></div>`
 }).join('')}</div>
 <div class="study-key"><span><i></i>Saved</span><span><i></i>Next reading</span><span><i></i>Upcoming</span></div>
 </section>`
}
function blindStats(s){
 const r=s.overall, m=r.identification, compare=r.contrast;
 const control=(label,x)=>`<tr><td>${label}</td><td>${x.exact} / 100</td><td>${pct(x.wer,1)}</td><td>${pct(x.cer,1)}</td></tr>`;
 const difference=(r.baseline.wer-r.text.wer)*100;
 return `<dl class="metrics">${stat('Exact texts',r.text.exact+' / 100','Ignoring punctuation and case')}
 ${stat('Word error',pct(r.text.wer,1),'Lower is better')}
 ${stat('Known passages',m.ordered+'%','10 choices · 10% chance')}
 ${stat('Within pairs',m.pair+'%','2 choices · 50% chance')}</dl>
 <div class="decoder"><section>
 <div class="row"><h2>Did the words match?</h2>${tag('No candidate texts')}</div>
 <div class="scroll"><table><tr><th>Decoder</th><th>Exact</th><th>Word error</th><th>Character error</th></tr>
 ${control('Ordered eye movements',r.text)}${control('Shuffled length cues',r.shuffled)}${control('Language only',r.baseline)}</table></div>
 <p>Word error was ${Math.abs(difference)<.05?'about the same as':fmt(Math.abs(difference))+' percentage points '+(difference>0?'lower':'higher')+' than'} the language comparison. Extra words can push error above 100%.</p>
 <div class="rule"></div><h3>Same spacing, different words</h3>
 <p>By word edits, the guess was closer to the actual passage ${compare.closer} times, tied ${compare.tie} times and closer to its paired alternative ${compare.farther} times.</p>
 <small>First encounters · ${s.first.text.exact} exact out of 10, ${pct(s.first.text.wer,1)} word error. The remaining 90 readings repeat the same texts.</small>
 </section><section><h2>Which known text?</h2>
 <p>A separate classifier compared each recording with other readings of all ten texts.</p>
 ${row('Relative movement',m.ordered+' / 100')}${row('Shuffled movement',m.shuffled+' / 100')}${row('Movement count only',m.count+' / 100')}
 <small>The trial’s entire layout and block were excluded from training. This test measures recognition within this library.</small></section></div>
 <section class="gap"><div class="row"><h2>Review the 100 guesses</h2><div class="actions">
 ${btn('Previous','blindPrev','',blindIndex===0)}<select aria-label="Reading number" id="blindNumber">${s.results.map((v,i)=>`<option value="${i}" ${i===blindIndex?'selected':''}>Reading ${i+1}</option>`).join('')}</select>${btn('Next','blindNext','',blindIndex===99)}</div></div>
 ${blindTrial(s,s.results[blindIndex])}</section>
 <section class="gap"><details><summary>Breakdown by passage and format</summary>
 ${['by_passage','by_layout'].map((field,i)=>`<div class="scroll"><table><tr><th>${i?'Format':'Passage'}</th><th>Exact</th><th>Word error</th><th>10-way</th><th>Pair</th></tr>
 ${s[field].map((b,j)=>`<tr><td>${i?blindFormat(s,j):'P'+(j+1)}</td><td>${b.text.exact}/10</td><td>${pct(b.text.wer,1)}</td><td>${b.identification.ordered}/10</td><td>${b.identification.pair}/10</td></tr>`).join('')}</table></div>`).join('')}</details></section>`
}
function blindFormat(s,j){
 const f=s.layouts[j];
 return safe(f.font)+' · '+f.columns+' columns · '+f.size+' px'
}
function blindTrial(s,r){
 const predicted=s.results.find(v=>v.target===r.match.ordered);
 return `<p class="note">Block ${r.block} · ${blindFormat(s,r.layout)} · ${r.events} movements · ${fmt(r.fps)} fps · ${pct(r.coverage,1)} tracked</p>
 <div class="callout warm gap"><b>Predicted wording</b><p class="quote">${safe(r.text)}</p></div>
 <div class="callout gap"><b>Text shown · P${r.target+1}</b><p class="quote">${safe(r.reference)}</p></div>
 <div class="mini">${mini('Word edits',r.grade.text.edits+' / '+r.grade.words)}
 ${mini('Character edits',r.grade.text.char_edits+' / '+r.grade.chars)}
 ${mini('Library choice','P'+(r.match.ordered+1)+(r.match.ordered===r.target?' · correct':' · missed'))}</div>
 <details><summary>Comparison predictions</summary>
 <small>Known library selection</small><p>${safe(predicted.reference)}</p>
 <small>Language only, using the same estimated word count</small><p>${safe(r.baseline)}</p>
 <small>Shuffled length cues</small><p>${safe(r.shuffled)}</p>
 <small>Saved prediction checksum</small><div class="mono">${safe(r.digest)}</div></details>`
}
function blindPage(){
 const s=blindStudy;if(!s)return '';
 const n=s.n, block=1+Math.floor(n/10), next=10-n%10,latest=s.runs[0]?.uid===s.uid;
 const label=n===0?'Start block 1':n%10?'Resume block '+block:'Start block '+block;
 const actions=s.complete?btn('Save results ↓','blindExport','primary')+(latest?btn('New study','blindNew'):''):btn(label,'blindStart','primary');
 const last=s.results.at(-1);
 const heading=intro('100 blind readings','One reader · 10 passages · 10 randomized formats · webcam only',btn('Study design','blindAbout')+actions);
 const main=`<dl class="metrics">
 ${stat('Readings saved',n+' / 100',Math.floor(n/10)+' of 10 blocks complete')}
 ${stat('Current block',block+' / 10',next+' reading'+(next===1?'':'s')+' remaining')}
 ${stat('Tracking retries',s.misses.length,s.attempts+' total attempts')}
 ${stat('Last recording',last?pct(last.coverage,1):'—',last?fmt(last.fps)+' fps · '+last.events+' movements':'Waiting for first reading')}</dl>
 <div class="decoder">${blindMap(s)}<div class="stack"><section><h2>Read at your own pace</h2>
 <ol class="how"><li>Open the webcam and center your face. Press <b>Space</b> when tracking is steady.</li>
 <li>Look at the center dot. Read the passage once, then press <b>Space</b> to save it.</li>
 <li>Press <b>Space</b> for the next reading. Press <b>Esc</b> to pause and close the camera.</li></ol>
 <small>The camera closes after each block. One reader should finish the full study. Keep the same distance from the screen.</small></section>
 <section><h2>Predictions stay hidden</h2>
 <p>EyeTrack saves each guess before scoring. After 100 usable readings you can compare the guessed words with the originals and see the separate ten-way recognition score.</p>
 <small>The decoder uses eye movements with a fixed English vocabulary. It cannot read the screen.</small></section></div></div>`;
 return heading+(s.complete?blindStats(s):main)+
 `<section class="gap"><div class="row"><h2>Study records</h2>${tag(s.uid?'On this computer':'Camera off','muted')}</div>
 ${s.uid?`<p>${s.n} usable readings · ${s.misses.length} rejected attempts · started ${when(s.created)}</p>
 ${s.misses.length?'<details><summary>Tracking issues</summary>'+s.misses.map(m=>'<p>Reading '+m.number+' · '+safe(m.reason)+'</p>').join('')+'</details>':''}
 <div class="actions gap">${s.runs.length>1?'<select aria-label="Saved study" id="blindHistory">'+s.runs.map(x=>'<option value="'+x.uid+'" '+(x.uid===s.uid?'selected':'')+'>'+when(x.created)+' · '+x.n+' readings</option>').join('')+'</select>':''}
 ${btn('Delete this study','blindErase','ghost danger')}</div>`:'<p>Each reading saves locally. Camera images and full face landmarks are discarded. No study has started.</p>'}</section>`
}

async function blindAction(a){
 const s=blindStudy;
 if(a==='blindAbout')return dialog('What is blind here?',`<p>Ten original, 20-word passages form five pairs. Words in corresponding positions have the same length within each pair. Two fixed-width fonts and five line widths produce ten layouts. Every passage appears in every layout once.</p>
 <h3 class="gap">Predict the wording</h3><p>The frozen decoder only observes movement angle, size, speed, duration and pauses. A fixed English model supplies word choices. The texts use its existing vocabulary. The model receives no target words, length, timing cue, screen positions or trial order.</p>
 <p>Word and character error compare the prediction with the text after converting to lowercase and removing punctuation. Compare with the shuffled and language-only controls.</p>
 <h3 class="gap">Recognize a known passage</h3><p>After the study, a separate classifier learns from eight other readings per passage. It excludes the test block and format. Chance is 10% across ten passages or 50% within a matched pair.</p>
 <p>Scores apply to this reader and these repeated texts. Recognition can depend on layout or familiarity. Reliable recovery of unfamiliar text remains unproven.</p>`,btn('Close','close','primary'));
 if(a==='blindStart'||a==='blindNew')return dialog(a==='blindNew'?'Start another study?':'Webcam reading block',`
 <p>${a==='blindNew'?'Your completed run will remain available. The new study uses the same ten passages in a fresh order.':'This block ends automatically after '+(10-s.n%10)+' usable readings.'}</p>
 <label>Camera<select id="blindDevice">${[0,1,2,3,4,5].map(i=>'<option>'+i+'</option>').join('')}</select></label>
 <p>Use with the reader’s consent. Sit still in steady lighting. Press Space to start, then again when you finish each passage. Take up to a minute per reading. Esc pauses the study.</p>
 <div class="callout gap">Only relative iris movements feed the decoder. The local journal, files and configured PostgreSQL database store measurements, targets and predictions. No video, microphone, screen capture, or facial expression data are saved.</div>`,btn('Cancel','close')+btn('Open webcam',a==='blindNew'?'blindFresh':'blindRun','primary'));
 if(a==='blindRun'||a==='blindFresh')return progress(await api('start',{task:'blind100',uid:s.uid,new:a==='blindFresh',device:+$('blindDevice').value}));
 if(a==='blindExport'&&s.complete){
  const {runs,...report}=s;
  return saveFile('eyetrack-blind-'+s.uid+'.json',JSON.stringify(report,null,2))
 }
 if(a==='blindPrev'||a==='blindNext'){blindIndex=Math.max(0,Math.min(99,blindIndex+(a==='blindPrev'?-1:1)));render();return}
 if(a==='blindErase')return dialog('Delete this study?',`<p>This removes the schedule, ${s.n} saved readings, ${s.misses.length} rejected attempts and their predictions from the local journal and synchronized storage. Exported copies stay on disk.</p>`,btn('Cancel','close')+btn('Delete study','blindRemove','danger'));
 if(a==='blindRemove'){await api('erase_blind',{uid:s.uid});modal.close();await refresh();await switchTab('blind')}
}
document.addEventListener('change',e=>{
 if(e.target.id==='blindNumber'){blindIndex=+e.target.value;render()}
 if(e.target.id==='blindHistory')api('blind',{uid:e.target.value}).then(s=>{blindIndex=0;blindStudy=s;render()}).catch(failure)
});
