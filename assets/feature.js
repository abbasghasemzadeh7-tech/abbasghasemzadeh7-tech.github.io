'use strict';
const q=s=>document.querySelector(s),root=document.documentElement;
const labels={roc_auc:['Held-out ROC-AUC','ROC-AUC خارج از fold'],average_precision:['Average precision','میانگین Precision'],accuracy:['Accuracy','دقت'],balanced_accuracy:['Balanced accuracy','دقت متوازن'],mean_fold_auc:['Mean fold AUC','میانگین AUC در foldها'],mean_pairwise_jaccard:['Selection stability (Jaccard)','پایداری انتخاب (Jaccard)']};
let lang='en',data=null;
try{lang=localStorage.getItem('lang')==='fa'?'fa':'en';root.dataset.theme=localStorage.getItem('theme')==='light'?'light':'dark'}catch{}
const tr=(a,b)=>lang==='fa'?b:a, fmt=n=>n==null?'—':Number(n).toFixed(4);
function cell(tag,text){const el=document.createElement(tag);el.textContent=text;return el}
function render(){
  root.lang=lang;root.dir=lang==='fa'?'rtl':'ltr';q('#language').textContent=lang==='fa'?'EN':'FA';
  document.querySelectorAll('[data-fa]').forEach(e=>{if(!e.dataset.en)e.dataset.en=e.textContent;e.textContent=tr(e.dataset.en,e.dataset.fa)});
  q('#metric').querySelectorAll('option').forEach(e=>e.textContent=tr(...labels[e.value]));
  if(!data)return;
  const metric=q('#metric').value,chart=q('#metricChart');
  chart.replaceChildren();let rs=[...data.results].sort((a,b)=>(b[metric]??-1)-(a[metric]??-1));
  for(const r of rs){
    const row=cell('div','');row.className='fs-row';
    const name=cell('span',r.method);const track=cell('div','');track.className='fs-track';
    const bar=cell('div','');bar.className='fs-bar';bar.style.width=(r[metric]===null?0:100*r[metric])+'%';track.append(bar);
    row.append(name,track,cell('b',fmt(r[metric])));chart.append(row)
  }
  q('#metricNote').textContent=metric==='mean_pairwise_jaccard'?tr('0–1 pairwise overlap of the selected subsets across five outer folds. All-feature baseline omitted.','همپوشانی بین زیرمجموعه‌های پنج fold خارجی، از صفر تا یک. مدل پایه در این شاخص محاسبه نمی‌شود.'):tr('Scale: 0–1. Metrics are pooled held-out predictions except mean fold AUC.','مقیاس صفر تا یک. به‌جز میانگین AUC در foldها، شاخص‌ها بر اساس پیش‌بینی خارج از fold هستند.');
  const selectedRow=data.results.find(r=>r.method===q('#subsetMethod').value);
  const counts=data.features.map((name,i)=>({name,count:selectedRow.selected_by_fold.filter(f=>f.includes(i)).length})).filter(v=>v.count>0).sort((a,b)=>b.count-a.count||a.name.localeCompare(b.name));
  q('#frequency').replaceChildren();
  for(const v of counts){const row=cell('div','');row.className='fs-row';const track=cell('div','');track.className='fs-track';const bar=cell('div','');bar.className='fs-bar';bar.style.width=20*v.count+'%';track.append(bar);row.append(cell('span',v.name),track,cell('b',v.count+'/5'));q('#frequency').append(row)}
  q('#convergence').replaceChildren();
  for(let i=0;i<data.steps;i++){const row=cell('tr','');row.append(cell('td',i+1));for(const m of ['GA','PSO','ACO']){const values=data.wrapper_search[m].map(f=>f.inner_auc[i]);row.append(cell('td',fmt(values.reduce((a,b)=>a+b,0)/values.length)))}q('#convergence').append(row)}
  q('#results').replaceChildren();for(const r of data.results){const row=document.createElement('tr');for(const v of [r.method,r.features,fmt(r.roc_auc),fmt(r.average_precision),fmt(r.accuracy),fmt(r.balanced_accuracy),fmt(r.mean_fold_auc)+' ± '+fmt(r.sd_fold_auc),fmt(r.mean_pairwise_jaccard)])row.append(cell('td',v));q('#results').append(row)}
}
q('#theme').onclick=()=>{root.dataset.theme=root.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('theme',root.dataset.theme)}catch{}};
q('#language').onclick=()=>{lang=lang==='en'?'fa':'en';try{localStorage.setItem('lang',lang)}catch{}render()};
q('#metric').onchange=render;q('#subsetMethod').onchange=render;
render();fetch('assets/feature_benchmark.json').then(r=>{if(!r.ok)throw Error('data unavailable');return r.json()}).then(x=>{data=x;render()}).catch(()=>{q('#metricNote').textContent=tr('Could not load benchmark. Download the JSON directly.','داده مقایسه بارگذاری نشد؛ JSON را مستقیماً دانلود کنید.')});
