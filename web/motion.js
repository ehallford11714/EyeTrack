'use strict';
let motionId=null,motionView,study;
async function loadMotion(){
 motionView=await api('motion',{id:motionId});
 if(!study)study=await api('study');
}
const roles={det:'determiner',sg:'singular noun',pl:'plural',base:'base verb',third:'3rd person singular',prep:'preposition / particle',other:'unclassified',adj:'adjective',adv:'adverb',past:'past verb',progressive:'progressive'};
function construction(d){
 if(!d.construction?.length)return '';
 return `<details open><summary>Why this ranking?</summary><p class="note">The saved score adds a layout penalty to the path, jumps and spectrum distance. The grammar experiment replaces the layout penalty with a small word-order and agreement penalty. Lower scores are closer.</p>
 ${d.construction.map((r,i)=>`<div class="rule"></div><b>${i+1}. ${short(d.names[r.id])}</b>
 <div class="tagrow gap">${r.parts.map(t=>`<div class="part"><strong>${safe(t.word)}</strong><small>${safe(t.ending?t.root+' + '+(t.ending==='ies'?'s → '+t.word:t.ending):t.root)} · ${safe(roles[t.role])}</small></div>`).join('')}</div>
 <small>Original · ${r.motion.toFixed(5)} + ${r.layout.toFixed(5)} layout ≈ ${r.original.toFixed(5)}</small>
 <small>Grammar experiment · ${r.motion.toFixed(5)} + ${r.grammar.toFixed(5)} grammar ≈ ${r.adjusted.toFixed(5)}</small>`).join('')}
 <small>The grammar comes from supplied texts. The saved decision remains unchanged.</small>
 ${d.magnitudes?.length?'<div class="rule"></div><h3>Velocity spectrum alone</h3><small>Two nearest earlier training examples per text. Magnitudes only. Lower is closer.</small>'+d.magnitudes.map((r,i)=>row((i+1)+'. '+short(d.names[r.id]),r.distance.toFixed(5))).join(''):''}</details>`
}
function distribution(slots){
 if(!slots?.length)return '';
 return `<div class="slotlist">${slots.map(s=>`<details><summary class="tag ${s.uncertain?'warn':''}">${safe(s.choices[0][0])}${s.uncertain?' ?':''}</summary>
 <div>${s.choices.map(([w,p])=>row(safe(w===' '?'space':w),pct(p,1))).join('')}
 <small>Context weights</small>
 ${s.attention.map((p,j)=>p?row(['Two before','Previous','Next','Two after'][j],pct(p,1)):'').join('')}</div></details>`).join('')}</div>`
}
function prediction(r){
 const g=r.score;
 return `<div class="callout warm gap"><h3>${r.training?'Experimental prediction':'Zero-shot guess'} · ${r.slots.filter(t=>t.uncertain).length} of ${r.count} uncertain</h3>
 <p class="quote">${safe(r.text)}</p><small>${r.training?'Predicted from your labeled readings. Unseen words may be missing.':'An unrelated English text supplied the vocabulary. Eye movements suggest rough word lengths. The guess can be entirely wrong.'}</small></div>
 <h3 class="gap">Alternatives and context</h3><small>Choose a word to inspect relative weights. Question marks indicate uncertain choices. The weights are uncalibrated.</small>
 ${distribution(r.slots)}
 <details><summary>Compare other predictions</summary>
 ${[['Before grammar',r.before_grammar],['Independent choices',r.independent],['Shuffled movement',r.shuffled],['Language only · same estimated length',r.baseline],['Character estimate',r.spelling]].filter(x=>x[1]).map(([k,v])=>`<small>${k}</small><p>${safe(v)}</p>`).join('')}
 ${distribution(r.characters)}</details>
 ${g?`<div class="callout gap">${row('Word error rate',pct(g.errors,g.words))}${row('Shuffled movement',pct(g.shuffled,g.words))}${row('Language only',pct(g.baseline,g.words))}<small>Lower is better. Insertions can push error above 100%.</small></div>`:''}`
}
function studyPanel(){
 const t=study.attention,l=study.letters,g=study.grammar;
 return `<section class="gap"><div class="row"><h2>How much wording survives?</h2>${tag('Public data','muted')}</div>
 <p>${fmt(t.trials)} page readings from ${t.readers} people in the <a href="https://github.com/ahnchive/SB-SAT" target="_blank" rel="noreferrer">SB-SAT study</a>. An entire passage was excluded from training each time. A research eye tracker supplied the movements.</p>
 <div class="mini">${mini('Exact pages',t.exact+' / '+fmt(t.trials))}${mini('Independent word error',pct(t.independent,t.words))}${mini('Attention word error',pct(t.errors,t.words))}</div>
 <small>Shuffled movement · ${pct(t.shuffled,t.words)} error. Language alone at the same predicted length · ${pct(t.baseline,t.words)}. Errors include insertions, substitutions and omissions, so rates can exceed 100%.</small>
 <details><summary>Zero-shot and grammar checks</summary><p>On ${g.trials} first-page readings, zero-shot recovered ${g.zero_exact} pages with ${pct(g.zero,g.words)} word error. The matched language control had ${pct(g.zero_prior,g.words)}. After personal training, attention gave ${pct(g.attention,g.words)} and adding grammar gave ${pct(g.grammar,g.words)}.</p></details>
 <details open><summary>Which signals help identify a known passage?</summary>
 <small>Separate four-way test · 90 held-out readers · 360 readings · 25% chance. Each row adds a signal to the previous row. Bars show accuracy on a 0–100% scale.</small>
 ${study.axes.map((a,i)=>`<div class="line"><span>${i?'+ ':''}${safe(a.name)}</span><b>${pct(a.correct,a.trials)}</b></div><div class="axisbar"><div style="width:${100*a.accuracy}%"></div></div>`).join('')}
 <small>No incremental change clearly exceeded reader-level uncertainty. These results use research recordings. The webcam does not measure pupil dilation here.</small></details>
 <details><summary>A–Z estimates from words</summary>
 <p>These are word-level associations. They cannot establish a signature for a single printed letter. ${fmt(l.samples)} first visits. Mean recall for ${l.classes} observed initials was ${pct(l.balanced,1)}. Uniform guessing gives ${pct(1,l.classes)}. X and Z had no initial examples.</p>
 <small>Rows use words containing each letter anywhere. One observation contributes to multiple rows. Presence is balanced accuracy for detecting that letter anywhere, with chance at 50%. Angle uses forward jumps.</small>
 <div class="scroll"><table><tr><th>Letter</th><th>Forms</th><th>Gap ms</th><th>Angle °</th><th>Jump °</th><th>°/s</th><th>Next left</th><th>Presence</th></tr>
 ${Object.entries(l.letters).map(([c,v])=>{const d=v.contains;return `<tr><td>${c}</td><td>${d.types}</td><td>${d.gap[1]}</td><td>${d.angle[1]}</td><td>${d.amplitude[1]}</td><td>${d.speed[1]}</td><td>${d.left_pct}%</td><td>${pct(v.presence_accuracy,1)}</td></tr>`}).join('')}</table></div><small>Small groups are unstable. Use Alphabet to measure your own isolated responses.</small></details></section>`
}

function motionPage(){
 const m=motionView,item=m.item,r=item?.result;
 const withheld=state.history.find(h=>h.task==='passage'&&h.mode!=='train'&&!h.error&&h.choice===null);
 const panel=item?`<div class="row"><h2>Reading #${item.id}</h2>${tag(item.mode==='train'?'Practice':item.mode==='test'?'Graded':r?'Blind prediction':'Needs transcript','muted')}</div>
 <small>${when(item.happened)} · ${item.signal.fps} fps · ${pct(item.signal.coverage,1)} tracked</small>
 <div class="mini">${mini('Eye movements',item.signal.events.length)}${mini('Leftward',item.left)}${mini('Right–left–right',item.turns)}</div>
 ${r?prediction(r):''}${optSummary(item.signal.optics)}
 ${item.label?`<h3 class="gap">Entered transcript</h3><p>${safe(item.label)}</p>`:btn(r?'Grade against actual text':'Label this practice reading','motionLabel','primary gap')}
 <div class="actions gap">${btn('Forget recording','motionForget','danger ghost')}</div>`:
 `<div class="row"><h2>Read something new</h2>${tag('No calibration')}</div><p>Pick a short passage outside EyeTrack. The camera reads relative iris motion. The app cannot see your screen.</p>
 <ol class="how"><li>Open the text in another window or on paper.</li><li>Choose <b>New reading</b>, then press Space in the camera preview. Start reading after the countdown.</li><li>Review the guess before entering the actual words. You can grade a prediction once.</li></ol>
 <div class="callout warm">The words are speculative. The research test below found no reliable way to recover an unseen passage.</div>`;
 stage.innerHTML=intro('Unknown text','Predict words from the order, direction, speed and timing of eye movements.',btn('Import iris CSV','motionImport')+btn('New reading','motionStart','primary'))+
 `<div class="grid"><div class="stack"><section><h2>Prediction mode</h2>
 <label>Method<select id="motionMode"><option value="zero">Zero-shot · no training</option><option value="train">Record practice text</option><option value="infer" ${m.training<3?'disabled':''}>Personal model</option></select></label>
 <p class="note">Zero-shot uses rough length cues and a language model. Three different labeled practice readings unlock the personal model.</p>${row('Practice texts',m.training)}${row('Learned words',m.words)}</section>
 ${withheld?`<section><h2>Withheld prediction</h2><p class="note">#${withheld.id} · ${when(withheld.happened)}</p><p>Inspect the closest known text and its grammar score.</p>${btn('Review best guess','view:'+withheld.id,'gap')} ${btn('Try zero-shot','revisit:'+withheld.id,'ghost gap')}</section>`:''}
 <section><h2>Independent readings</h2>${m.history.length?`<label>Saved locally<select id="motionHistory">${m.history.map(h=>`<option value="${h.id}" ${h.id===item?.id?'selected':''}>#${h.id} · ${when(h.happened)} · ${h.mode}</option>`).join('')}</select></label>`:'<small>Your practice readings and blind predictions will appear here.</small>'}</section>
 </div><div><section>${panel}</section>${studyPanel()}</div></div>`;
 if($('motionHistory'))$('motionHistory').onchange=async e=>{motionId=Number(e.target.value);await switchTab('motion')}
}
async function motionAction(a,id){
 const item=motionView?.item;
 if(a==='revisit'){
   const r=await api('reanalyze',{id:Number(id)});
   return dialog('Trial #'+id+' · movement only',`<p>${r.count} jumps · ${r.left} leftward · ${r.turns} right–left–right patterns. Includes possible line returns. Uses stored jump features without any text or absolute positions.</p>`+prediction(r.result),btn('Close','close'))
 }
 if(a==='motionStart'||a==='motionImport'){
   const camera=a==='motionStart';
   return dialog(camera?'Read your own text':'Import iris motion',`<p>${safe($('motionMode').selectedOptions[0].text)}</p>
   ${camera?opticOption()+'<label>Webcam<select id="mDevice">'+[0,1,2,3,4,5].map(n=>'<option>'+n+'</option>').join('')+'</select></label><label>Time limit<select id="mSeconds">'+[15,30,60,90].map(n=>'<option value="'+n+'">'+n+' seconds</option>').join('')+'</select></label><p>Have your text ready behind the app. Press Space at preview. Bring the text forward during the countdown. Click Finish reading when done. Esc cancels in the camera window.</p>':'<label>CSV with ms, u and v<input type="file" id="irisFile" accept=".csv"></label><p>Use relative iris offsets in eye widths. Only the reading phase is processed.</p>'}
   <p class="note">Use with consent. Movement summaries and any transcript you enter stay in local files and the local database. No video, face landmarks or screen contents are saved.</p>`,btn('Cancel','close')+btn(camera?'Open webcam':'Process file',camera?'motionRecord':'motionLoad','primary'))
 }
 if(a==='motionRecord')return progress(await api('start',{task:'motion',mode:$('motionMode').value,device:+$('mDevice').value,seconds:+$('mSeconds').value,optics:$('optics').checked}));
 if(a==='motionLoad'){
   const file=$('irisFile').files[0];if(!file||file.size>3000000)throw Error('Select a CSV under 3 MB.');
   motionId=(await api('motion_csv',{mode:$('motionMode').value,csv:await file.text()})).id
 }
 if(a==='motionLabel')return dialog(item.result?'Grade the frozen guess':'Train on this reading','<label>English transcript<textarea id="transcript" maxlength="4500"></textarea></label><small>Enter the actual passage. Punctuation and case are ignored. Graded tests never enter training.</small>',btn('Cancel','close')+btn('Save','motionConfirm','primary'));
 if(a==='motionConfirm'){await api('motion_label',{id:item.id,text:$('transcript').value});motionId=item.id}
 if(a==='motionForget')return dialog('Forget this reading?','Remove the saved movements, guess and transcript. Earlier guesses from other trials stay unchanged.',btn('Cancel','close')+btn('Forget','motionRemove','danger'));
 if(a==='motionRemove'){await api('forget',{id:item.id});motionId=null}
 modal.close();await refresh();await switchTab('motion')
}
