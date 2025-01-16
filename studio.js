'use strict';
const $=id=>document.getElementById(id);
const detail=["AdapterLens", "Adaptation", "Train a small adapter, then compare responses and next-label probabilities on the same prompts."];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=n=>n==null?'—':(n*100).toFixed(1)+'%';
const fmt=n=>n==null?'—':Number(n).toFixed(4);
const num=n=>String(n).padStart(2,'0');
const note=s=>'<p class="note">'+esc(s)+'</p>';
const group=(name,html)=>'<details><summary>'+esc(name)+'</summary>'+html+'</details>';
const table=(heads,rows)=>'<div class="scroll"><table><thead><tr>'+heads.map(v=>'<th>'+esc(v)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const kpis=o=>'<div class="kpis">'+Object.entries(o).map(([key,value])=>'<div class="kpi"><b>'+esc(value)+'</b>'+esc(key)+'</div>').join('')+'</div>';
let cfg,project=2,busy=false,serial=0;
async function api(path,body){
 const res=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json','X-Studio':'local'},body:JSON.stringify(body)}:{});
 const result=await res.json();
 if(!res.ok)throw Error(result.error||'Request failed');
 return result;
}
function controls(n){
 const d=cfg.defaults;
 const label=(k,v)=>'<label for="'+k+'">'+esc(v)+'</label>';
 const field=(k,v,kind='text')=>label(k,v)+'<input id="'+k+'" type="'+kind+'" value="'+esc(d[k])+'" '+(kind==='number'?'step="any" required':'')+'>';
 const area=(k,v,r=6,value=d[k])=>label(k,v)+'<textarea spellcheck="false" id="'+k+'" rows="'+r+'">'+esc(value)+'</textarea>';
 const file=(k,v,accept='.png,.jpg,.jpeg')=>label(k,v)+'<input type="file" multiple id="'+k+'" accept="'+accept+'">';
 const select=(k,v,items)=>label(k,v)+'<select id="'+k+'">'+items.map(i=>'<option>'+esc(i)+'</option>').join('')+'</select>';
 return area('test','Test prompts · one per line',6)+field('rank','Adapter rank · 1–24','number')+field('steps','Optimization steps · 1–500','number')+group('Training data',note('Each triple contains a prompt, the base label and the new target label. Unknown words share one embedding.')+area('train','Training triples · JSON',11,JSON.parse(d.train).map(x=>JSON.stringify(x)).join(',\n').replace(/^/,'[')+']'));

}
function history(){
 $('history').innerHTML='<option value="">Previous runs</option>'+cfg.history.filter(r=>r.project===project).map(r=>'<option value="'+esc(r.id)+'">'+esc(r.created)+' · '+esc(r.id.slice(-4))+'</option>').join('');
}
function openProject(n){
 if(busy)return;
 project=n;serial++;
 const [title,area,desc]=detail;
 $('title').textContent=title;$('subtitle').textContent=desc;
 $('crumb').textContent=area+'  /  '+num(n);
 $('fields').innerHTML=controls(n);
 history();
 $('tag').textContent='Ready';
 $('res').innerHTML='<h3>Example result</h3>'+note('This saved example uses the original project settings. Run the experiment to generate a new result.')+view({report:cfg.sample,project:n,files:[]})+note('Run history contains results from this computer only.');
}
function chart(values){
 const peak=Math.max(1e-12,...values);
 return '<div class="signal">'+values.map((v,i)=>'<i title="Layer '+(i+1)+' • '+fmt(v)+'" style="height:'+Math.max(2,100*v/peak)+'%"></i>').join('')+'</div>';
}
function view(rec){
 const {project:n,report:r,id,files}=rec;
 const base='/file/'+id+'/';
 return kpis({'Changed':r.changed+' / '+r.count,'Starting loss':fmt(r.initial_loss),'Final loss':fmt(r.final_loss)})+
 table(['Prompt','Base','Adapted','JS (nats)'],r.comparisons.map(x=>[x.prompt,x.base,x.adapted,fmt(x.js_nats)]))+
 '<h3>Mean activation change by layer</h3>'+chart(r.comparisons[0].layer_rms.map((_,i)=>r.comparisons.reduce((s,x)=>s+x.layer_rms[i],0)/r.count))+note('RMS difference averaged over prompts. Hover for exact values.');

}
function display(rec){
 $('tag').textContent='Saved';
 $('res').innerHTML=note(rec.created)+view(rec)+'<h3>Download files</h3><div class="files">'+rec.files.map(file=>'<a download href="/file/'+rec.id+'/'+file+'">'+esc(file)+'</a>').join('')+'</div>'+group('Inspect JSON','<pre>'+esc(JSON.stringify(rec.report,null,2))+'</pre>');

}
function fileData(f){
 return new Promise((resolve,reject)=>{
  const reader=new FileReader();reader.onerror=()=>reject(Error('Could not read file'));
  reader.onload=()=>resolve({name:f.name,data:String(reader.result).split(',')[1]});
  reader.readAsDataURL(f);
 });
}
async function inputs(){
 const d=structuredClone(cfg.defaults);
 for(const key of Object.keys(d)){
  if(key==='docs'){Object.keys(d.docs).forEach((name,i)=>d.docs[name]=$('doc'+i).value)}
  else d[key]=$(key).value;
 }
 let total=0;
 for(const input of document.querySelectorAll('input[type=file]')){
  const files=Array.from(input.files);
  total+=files.reduce((s,f)=>s+f.size,0);
  if(total>32*1024*1024)throw Error('Limit all uploads to 32 MB.');
  d[input.id]=await Promise.all(files.map(fileData));
 }
 return d;
}
async function perform(action,keep=false){
 if(busy)return;
 busy=true;$('run').disabled=true;$('history').disabled=true;$('tag').textContent='Working';
 if(!keep)$('res').innerHTML='<progress></progress>'+note('Running locally. This can take a few seconds.');
 try{
  const result=await action();
  cfg.history=[result,...cfg.history.filter(x=>x.id!==result.id)].slice(0,80);
  history();$('history').value=result.id;display(result);
 }catch(e){
  $('tag').textContent='Check input';
  if(!keep)$('res').innerHTML='';
  $('res').insertAdjacentHTML('afterbegin','<p class="bad">'+esc(e.message)+'</p>');
 }finally{busy=false;$('run').disabled=false;$('history').disabled=false}
}
async function start(){
 cfg=await api('/config');
 $('reset').onclick=()=>openProject(project);
 $('history').onchange=()=>{const id=$('history').value;if(id)perform(()=>api('/run/'+id))};
 $('form').onsubmit=e=>{e.preventDefault();perform(async()=>api('/run',{project,inputs:await inputs()}))};
 openProject(project);
}
start().catch(e=>{$('res').textContent=e.message});
