'use strict';
let shape, nodes=null, sourceId=null, shapeMode='paired', angle=.42, tilt=-.27, zoom=1, mark=0, revision=0;
let bins=3, dwell=240, radius=13, meshRate=120, meshLegacy=false;
function geometryPage(){
 const valid=state.history.filter(r=>!r.error);
 const option=(v,label,sel)=>`<option value="${v}" ${sel?'selected':''}>${safe(label)}</option>`;
 const range=(k,name,a,b,value,unit)=>`<label>${name} <output id="${k}val">${value}${unit}</output>
 <input type="range" id="${k}" min="${a}" max="${b}" value="${value}"></label>`;
 stage.innerHTML=intro('3D studio','Construct a path, encode its motion and inspect the geometry after decoding.',btn('Research basis','science')+btn('Export OBJ ↓','obj','primary'))+
 `<div class="grid sculpt"><div class="stack"><section><h2>Signal source</h2>
 <select id="origin" aria-label="Signal source">${option('','Construct a movement',!sourceId)}${option('seed','Seed 1 · simulated',sourceId==='seed')}${valid.map(r=>option(r.id,'#'+r.id+' · '+r.task+' · '+when(r.happened),sourceId===r.id)).join('')}</select>
 ${sourceId?'<label>Output grid<select id="meshRate">'+[30,60,120,240].map(r=>option(r,r+' Hz',meshRate===r)).join('')+'</select></label><small>Only the path is upsampled. Spectral relief uses the saved coefficients.</small>':''}
 <label>Geometry<select id="shapeMode">
 ${sourceId?'':option('paired','Paired views · X, Y, Z',shapeMode==='paired')}
 ${option('time','Gaze path · time as depth',shapeMode==='time')}
 ${option('speed','Gaze path · speed as depth',shapeMode==='speed')}
 ${option('spectrum','Relief · spectral magnitude',shapeMode==='spectrum')}</select></label>
 <div id="editors"></div>
 ${sourceId?'':range('bins','Spectral bins per axis',1,9,bins,' / 9')+range('dwell','Time at each target',90,600,dwell,' ms')}
 ${shapeMode!=='spectrum'?range('radius','Tube radius',4,30,radius,' units'):''}
 </section></div>
 <div class="stack"><section><div class="row"><h2>Decoded geometry</h2>${tag(sourceId==='seed'?'Seed 1 · simulated':sourceId?'Saved recording':'Constructed signal',sourceId&&sourceId!=='seed'?'':'warn')}</div>
 <div class="meshbox"><canvas id="mesh" width="1150" height="920" aria-label="Interactive 3D mesh. Drag to rotate, scroll to zoom."></canvas>
 <div class="meshinfo" id="meshinfo">Encoding…</div></div>
 <div class="row"><small>Drag to rotate · Scroll to zoom</small>${btn('Reset view','orient','ghost')}</div>
 <div id="meshmetrics"></div><p id="meaning" class="callout"></p>
 <div class="actions gap">${btn('Save front matrix','front') }${shapeMode==='paired'?btn('Save side matrix','side'):''}</div>
 <div id="geoerr" class="error"></div></section>
 <section><h2>What can we reconstruct?</h2><p>One calibrated recording gives two screen coordinates over time. A second aligned projection can supply the missing coordinate. Time, speed and spectral magnitude are design choices for visualization.</p><p class="note">The mesh uses arbitrary display units. It does not measure the shape of an object you looked at. Exported files may reveal gaze patterns.</p></section>
 </div></div>`;
 $('origin').onchange=e=>{meshLegacy=false;sourceId=e.target.value==='seed'?'seed':Number(e.target.value)||null;if(sourceId)shapeMode='time';geometryPage()};
 if($('meshRate'))$('meshRate').onchange=e=>{meshLegacy=false;meshRate=Number(e.target.value);buildShape()};
 $('shapeMode').onchange=e=>{shapeMode=e.target.value;geometryPage()};
 for(const id of ['bins','dwell','radius'])if($(id)){
  $(id).oninput=e=>{$(id+'val').value=e.target.value+({bins:' / 9',dwell:' ms',radius:' units'})[id]};
  $(id).onchange=e=>{const n=+e.target.value;if(id==='bins')bins=n;if(id==='dwell')dwell=n;if(id==='radius')radius=n;buildShape()}
 }
 const canvas=$('mesh');
 let drag=null;
 canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
 canvas.onpointermove=e=>{if(!drag)return;angle+=(e.clientX-drag[0])*.012;tilt+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];drawShape()};
 canvas.onlostpointercapture=canvas.onpointerup=()=>drag=null;
 canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.33,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));drawShape()};
 buildShape()
}
async function buildShape(){
 const count=++revision;
 try{
  const g=await api('geometry',{mode:shapeMode,points:sourceId?null:nodes,id:sourceId,keep:bins,dwell,radius,rate:meshRate,legacy:meshLegacy});
  if(count!==revision||tab!=='geometry')return;
  shape=g;
  if(!sourceId)nodes=g.controls;
  $('geoerr').textContent='';
  $('meshinfo').textContent=fmt(g.vertices.length)+' vertices   /   '+fmt(g.faces.length)+' triangles';
  $('meshmetrics').innerHTML='<div class="mini">'+mini('Front retained',pct(g.size,g.capacity))+mini(sourceId?'Original RMSE':'Front RMSE',fmt(g.front_error)+' px')+(g.rmse3!=null?mini('3D RMSE',fmt(g.rmse3)+' units'):mini(meshLegacy?'Original points':'Path points',g.path.length))+'</div>';
  $('meaning').textContent=({paired:'Known projections. The front supplies X, the side supplies Z, and both share Y. The error compares decoded vertices along the center path with the designed trajectory before meshing.',time:'Z encodes elapsed time. Depth increases from the first sample to the last.',speed:'Z encodes log speed from the decoded positions. Fast jumps rise above slow motion.',spectrum:'The surface spans time and frequency. Height encodes log magnitude across both velocity channels. Phase is used for the separate path reconstruction.'})[shapeMode];
  paintEditors();drawShape()
 }catch(e){if($('geoerr')){$('geoerr').textContent=e.message;shape=null}}
}
function paintEditors(){
 if(!nodes||sourceId||!$('editors'))return;
 const paired=shapeMode==='paired';
 const fields=paired?[0,2]:[0];
 $('editors').innerHTML=`<div class="rule"></div><div class="row"><h3>${nodes.length} targets</h3>${btn('Preset','preset','ghost')}</div>${fields.map(k=>`<small>${k?'Side · horizontal Z':'Front · horizontal X, vertical Y'}</small><canvas id="panel${k}" class="panel" width="600" height="360"></canvas>`).join('')}
 <small>Drag targets. Click empty space in front to add one. ${paired?'The side view shares the same height and target order.':''}</small>
 <div class="row gap">${btn('New path','newpath')}${btn('Remove target','remove','',nodes.length<3)}</div>`;
 for(const k of fields){
  const c=$('panel'+k);
  function xy(e){const r=c.getBoundingClientRect();return [Math.max(0,Math.min(1200,Math.round((e.clientX-r.left)*1200/r.width))),Math.max(0,Math.min(720,Math.round((e.clientY-r.top)*720/r.height)))]}
  let moving=false;
  c.onpointerdown=e=>{
   let [x,y]=xy(e), d=nodes.map(v=>Math.hypot(v[k]-x,v[1]-y)), m=Math.min(...d);
   if(m>60&&!k&&nodes.length<32){nodes.push([x,y,600]);mark=nodes.length-1}
   else mark=d.indexOf(m);
   moving=true;c.setPointerCapture(e.pointerId);redraw()
  };
  c.onpointermove=e=>{if(!moving)return;const [x,y]=xy(e);nodes[mark][k]=x;if(!k)nodes[mark][1]=y;redraw()};
  c.onpointerup=c.onpointercancel=()=>{if(moving){moving=false;buildShape()}};
 }
 function redraw(){
  for(const k of fields){
   const c=$('panel'+k),g=c.getContext('2d');
   g.clearRect(0,0,600,360);g.lineWidth=1;g.strokeStyle='#daebe6';
   for(let x=0;x<=600;x+=60){g.beginPath();g.moveTo(x,0);g.lineTo(x,360);g.stroke();g.beginPath();g.moveTo(0,x);g.lineTo(600,x);g.stroke()}
   g.lineWidth=4;g.strokeStyle='#277e72';g.beginPath();nodes.forEach(v=>g.lineTo(v[k]/2,v[1]/2));g.stroke();
   nodes.forEach((v,i)=>{g.beginPath();g.fillStyle=i===mark?'#da7626':'#087b67';g.arc(v[k]/2,v[1]/2,i===mark?14:9,0,7);g.fill()})
  }
 }
 redraw()
}
function drawShape(){
 const canvas=$('mesh');if(!canvas||!shape)return;
 const g=canvas.getContext('2d'), w=canvas.width,h=canvas.height;
 const gradient=g.createLinearGradient(0,0,w,h);gradient.addColorStop(0,'#173a42');gradient.addColorStop(1,'#091d27');g.fillStyle=gradient;g.fillRect(0,0,w,h);
 const v=shape.vertices,f=shape.faces;
 let min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
 v.forEach(p=>p.forEach((x,j)=>{min[j]=Math.min(min[j],x);max[j]=Math.max(max[j],x)}));
 const ctr=min.map((a,j)=>(a+max[j])/2);
 const rad=Math.max(1,...v.map(p=>Math.hypot(...p.map((x,j)=>x-ctr[j]))));
 const c=Math.cos(angle),s=Math.sin(angle),ct=Math.cos(tilt),st=Math.sin(tilt);
 function project(x,y,z){
  const a=c*x+s*z,b=-s*x+c*z,Y=ct*y-st*b,Z=st*y+ct*b;
  const factor=zoom*h*.416/(4-Z)*4;
  return [w/2+a*factor,h*.49-Y*factor,Z,a,Y]
 }
 g.strokeStyle='#2b4852';g.lineWidth=1;
 for(let i=-1.2;i<=1.21;i+=.2){
  for(const dir of [0,1]){
   g.beginPath();for(const k of [-1.2,1.2]){let p=project(dir?k:i,-.88,dir?i:k);g.lineTo(p[0],p[1])}g.stroke()
  }
 }
 const points=v.map(p=>project(...p.map((x,k)=>(x-ctr[k])/rad)));
 const faces=f.map(([a,b,c],i)=>[points[a],points[b],points[c],(points[a][2]+points[b][2]+points[c][2])/3,i]);
 faces.sort((a,b)=>a[3]-b[3]);
 for(const [a,b,c,z,i] of faces){
  let x=b[3]-a[3],y=b[4]-a[4],q=b[2]-a[2],X=c[3]-a[3],Y=c[4]-a[4],Q=c[2]-a[2];
  let nx=y*Q-q*Y,ny=q*X-x*Q,nz=x*Y-y*X,n=Math.hypot(nx,ny,nz)||1;
  if(nz<0)n*=-1;
  const light=Math.max(0,(-nx*.35+ny*.7+nz*.6)/n),spec=Math.pow(Math.max(0,(ny*.38+nz*.92)/n),14);
  const t=i/f.length,hue=193-45*t,lum=Math.min(87,27+light*37+spec*23+z*6);
  g.fillStyle='hsl('+hue+',64%,'+lum+'%)';g.strokeStyle=g.fillStyle;g.lineWidth=.95;
  g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.lineTo(c[0],c[1]);g.closePath();g.fill();g.stroke()
 }
}
function saveFile(name,content){
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:'application/octet-stream'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
function shapeAction(a){
 if(a==='science')return dialog('Scientific basis',`<p>${link('https://pubmed.ncbi.nlm.nih.gov/10516327/','Harwood et al.')} analyzed Fourier spectra of measured saccades. The sparse coefficients here keep phase so an inverse transform can approximate the recorded motion.</p><p>${link('https://eyetracking.upol.cz/Data/ETB_Popelka.pdf','Space–time visualization')} uses time as a third dimension. Speed and spectral relief are additional visualization choices.</p><p>${link('https://sam.ensam.eu/handle/10985/26191','Orthographic CAD reconstruction')} uses matching views. This editor supplies matched samples and known axes. ${link('https://xiwang1212.github.io/homepage/project_saliency/gaze_tracking.html','Real-world 3D gaze studies')} use additional geometry or sensors. A single XY path leaves depth undetermined.</p>`,btn('Close','close','primary'));
 if(a==='orient'){angle=.42;tilt=-.27;zoom=1;return drawShape()}
 if(a==='preset'){nodes=null;mark=0;return buildShape()}
 if(a==='newpath'){nodes=[[230,510,430],[930,180,830]];mark=0;return buildShape()}
 if(a==='remove'&&nodes?.length>2){nodes.splice(mark,1);mark=0;return buildShape()}
 if(!shape)throw Error('Wait for geometry to finish.');
 if(a==='obj'){
  const obj=['# EyeTrack '+shape.mode+' | arbitrary units','o EyeTrack',...shape.vertices.map(p=>'v '+p.join(' ')),...shape.faces.map(t=>'f '+t.map(i=>i+1).join(' '))].join('\n');
  saveFile('eyetrack-'+shape.mode+'.obj',obj+'\n')
 }
 if(['front','side'].includes(a)&&shape[a])saveFile('eyetrack-'+a+'.matrix.json',JSON.stringify(shape[a]))
}
