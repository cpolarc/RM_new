"""Build a 12-class offline editor for a real / Blender 1920×1080 dataset."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


def valid_object(obj):
    if not isinstance(obj, dict) or type(obj.get('cls')) is not int or not 0 <= obj['cls'] < 12:
        return False
    points = obj.get("q")
    if not isinstance(points, list) or len(points) != 4:
        return False
    for p in points:
        if not isinstance(p, list) or len(p) != 2:
            return False
        if not all(isinstance(v, (float, int)) and math.isfinite(v) and 0 <= v < dim
                   for v, dim in zip(p, (1920, 1080))):
            return False
    for i in range(4):
        a,b,c = points[i-2], points[i-1], points[i]
        if (b[0]-a[0])*(c[1]-b[1]) <= (b[1]-a[1])*(c[0]-b[0]):
            return False
    a,b,c,d = points
    return (a[0] < b[0] and d[0] < c[0] and a[1] < d[1] and b[1] < c[1] and
            abs(a[1]-b[1]) + abs(c[1]-d[1]) < d[1]-a[1] + c[1]-b[1])


def build(root: Path) -> Path:
    manifest = Path(root) / 'manifest.json'
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("清单应为非空 JSON 数组")
    seen = set()
    for row in rows:
        key = row['id']
        if type(key) is not int or key < 1 or key in seen:
            raise ValueError(f"样本编号无效或重复 {key}")
        if row.get("kind") not in ("real", "blender"):
            raise ValueError(f"样本来源无效 {key}")
        seen.add(key)
        file = Path(row["file"])
        if file.is_absolute() or ".." in file.parts or any(c in row["file"] for c in ":\\"):
            raise ValueError(f"仅支持相对路径 {file}")
        if not (manifest.parent/file).is_file():
            raise FileNotFoundError(file)
        if not isinstance(row['objects'], list) or not all(map(valid_object, row['objects'])):
            raise ValueError(f"标注无效，样本 {key}")
    payload = json.dumps(rows, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace("<", r"\u003c")
    signature = sha256(payload.encode()).hexdigest()[:24]
    out = manifest.with_name("review.html")
    html = HTML.replace('__HASH__', signature).replace('__MANIFEST__', payload)
    out.write_text(html, encoding="utf-8")
    return out


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' file: data:">
<title>装甲板四角审阅 · RM 2027</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#101419;--panel:#191e25;--line:#303741;--muted:#a1acbc;--ink:#f1f5f8;--mint:#61e4bf;--sun:#ffcd7c}
body{min-height:100dvh;display:flex;flex-direction:column;margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
button,select,input,textarea{border:1px solid #39424e;border-radius:7px;padding:7px 10px;background:#232a33;color:var(--ink);font:inherit;min-width:0}
select,button{cursor:pointer}button:hover:not(:disabled),select:hover,button.on{border-color:var(--mint);color:var(--mint)}
button:disabled{opacity:.4;cursor:default}button.accent{background:var(--mint);border-color:var(--mint);color:#0a2722;font-weight:700}
button.accent:hover:not(:disabled){color:#0a2722;background:#98f4d9}button.amber{color:var(--sun);background:#362b1f;border-color:#72562f}
input:focus,select:focus,textarea:focus{outline:1px solid var(--mint)}
h1{font-size:18px;margin:0;font-weight:650;letter-spacing:.04em}
header,nav,.row,.line,footer{display:flex;align-items:center;gap:9px}header,nav{padding:12px 18px}header{gap:12px;flex-wrap:wrap;background:var(--panel);border-bottom:1px solid var(--line)}
nav{flex-wrap:wrap;gap:7px}nav>*{padding:5px 7px}
nav select{max-width:156px}#focus{max-width:140px}
#kind{color:var(--mint)}#jump{font-weight:600}
#desc{color:#b4c9dd}
body.loading header,body.loading nav,body.loading main{pointer-events:none;opacity:.65}
@media(min-width:821px){body{height:100dvh}main{flex:1;min-height:470px!important;height:auto!important}}
@media(max-width:1220px){#rail{display:none}header{gap:8px}nav>*{font-size:13px}#focus{max-width:124px}}

small,.muted,footer{font-size:12px;color:var(--muted)}
mark{background:transparent;color:var(--mint);font-size:12px;font-weight:700;letter-spacing:.12em}
.space{flex:1 1 auto}.row{flex-wrap:wrap}.line{justify-content:space-between}
#rail{background:#34404b;width:clamp(50px,9vw,180px);border-radius:8px;overflow:hidden;height:6px}
#bar{background:var(--mint);height:100%;width:0}#jump{width:85px;text-align:center}
main{display:grid;grid-template-columns:minmax(0,1fr) 326px;gap:14px;padding:0 18px 14px;height:calc(100dvh - 123px);min-height:550px}
article,aside{border:1px solid var(--line);background:var(--panel);border-radius:13px;overflow:hidden}
article{display:flex;flex-direction:column}article .row{padding:10px 12px;border-bottom:1px solid var(--line)}article button{font-size:13px;padding:5px 9px}
#view{position:relative;flex:1;background:#090b0f;overflow:hidden;min-height:300px}
#stage{position:absolute;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
#hint{pointer-events:none;position:absolute;bottom:12px;left:50%;transform:translateX(-50%);max-width:93%;padding:7px 12px;background:#14181deb;border:1px solid #506068;color:#fff;font-size:13px;border-radius:8px}
footer{padding:10px 14px;flex-wrap:wrap;border-top:1px solid var(--line)}
aside{display:flex;flex-direction:column;overflow:auto}
section{padding:13px 16px;border-bottom:1px solid var(--line)}section:last-child{border-bottom:0}
section p{margin:7px 0 0}#source{display:block;overflow-wrap:anywhere;font-size:12px;color:var(--muted);margin-top:6px}
#frame{font-size:17px;font-weight:650}#badge{border-radius:6px;background:#2a333e;padding:3px 8px;font-size:12px}
#items{display:flex;gap:6px;margin:10px 0;flex-wrap:wrap}#items button{font-size:13px;display:flex;align-items:center;gap:6px}
i{height:8px;width:8px;border-radius:50%;background:#ff6e63}i.blue{background:#5cb9ff}
#coords{font:12px/1.7 ui-monospace,monospace;color:#b9c5d4;display:grid;grid-template-columns:1fr 1fr;gap:1px 8px;margin:9px 0}
#coords span:first-child{color:var(--mint)}
#category{flex:1}#note{width:100%;resize:vertical;height:55px;min-height:38px;margin:8px 0 4px}
#finish{margin-top:auto}#finish button{flex:1;padding:9px 7px}#finish #reset{padding:0;text-align:right;border:none;background:none;color:var(--muted);font-size:12px}
#save.error{color:var(--sun)}#name{max-width:26vw;text-overflow:ellipsis;overflow:hidden;white-space:nowrap}
@media(max-width:1100px){header{gap:8px;flex-wrap:wrap}mark,#rail{display:none}main{grid-template-columns:minmax(0,1fr) 300px}section{padding:9px 12px}}
@media(max-width:820px){main{display:flex;flex-direction:column;height:auto}article{height:60dvh;min-height:470px}aside{overflow:visible}nav,header{padding:8px}main{padding:0 8px 10px}header h1{font-size:16px}#name{max-width:55vw}}
</style>
</head>
<body class="loading">
<header><mark>RM 2027</mark><h1>装甲板四角审阅</h1><div id="rail"><div id="bar"></div></div><span id="progress"></span>
<span class="space"></span><small id="save"></small><button id="import">导入进度</button><input id="load" type="file" accept=".json,application/json" hidden>
<button id="export" title="含全部标注和审阅状态的 JSON 数组">导出全量</button><button class="accent" id="changes" title="只导出已审阅、改过标注或写过备注的记录">导出变更</button></header>
<nav>
<select id="status" aria-label="审阅状态"><option value="">全部状态</option><option value="pending">待审阅</option><option value="approved">已通过</option><option value="flagged">有疑问</option><option value="edited">已修改</option></select>
<select id="classFilter" aria-label="筛选类别"><option value="">全部类别</option></select>
<select id="kind" aria-label="筛选来源"><option value="">全部来源</option><option value="real">实拍</option><option value="blender">Blender 合成</option></select>
<select id="split" aria-label="筛选分组"><option value="">全部分组</option></select>
<select id="focus" aria-label="优先复查"><option value="">全部场景</option><option value="different">教师分类有分歧</option><option value="multi">多块装甲板</option><option value="mixed">同图多类别</option><option value="empty">无装甲板</option><option value="far">5 米远景</option></select>
<small id="match"></small><button id="clear">清除筛选</button><span class="space"></span>
<button id="prev">← 上一张</button><label>编号 <input id="jump" type="number" min="1" title="按回车跳转至指定样本"></label><button id="next">下一张 →</button>
</nav>
<main><article>
<div class="row"><strong id="name"></strong><small id="zoom"></small><span class="space"></span>
<button id="whole">全图</button><button id="detail">局部放大</button><button id="hide">隐藏标注</button></div>
<div id="view"><canvas id="stage"></canvas><div id="hint" hidden></div></div>
<footer>拖动角点微调 · 滚轮缩放 · 拖动画面平移 <span class="space"></span>空格按住看原图　Z 切换视图　← → 翻页</footer>
</article>
<aside>
<section><div class="line"><span id="frame"></span><span id="badge"></span></div>
<span id="source"></span><div class="line" style="margin-top:6px"><small id="desc"></small><small id="edited"></small></div></section>
<section><div class="line"><b id="count"></b><button id="add">＋ 添加目标</button></div>
<div id="items"></div>
<div class="row"><select id="category" aria-label="目标类别"></select><button id="remove">删除</button><button id="undo" title="撤销上次操作">撤销</button></div>
<div id="coords"></div>
<small id="teacher"></small>
<p class="muted">从左上起顺时针标出四角。星号表示教师分类与当前标注不同，几何分只反映两次定位的一致程度。</p>
</section>
<section id="finish">
<div class="line"><label for="note">审阅备注</label><button id="reset">恢复初始标注</button></div>
<textarea id="note" placeholder="可记录模糊、遮挡或漏标等问题"></textarea>
<div class="row"><button class="amber" id="flag">存疑　S</button><button class="accent" id="pass">通过　A</button></div>
<p class="muted">提交后自动翻页。本机只保留进度与改动，请导出变更备份。</p>
</section>
</aside>
</main>
<script id="manifest" type="application/json">__MANIFEST__</script>
<script>
'use strict';
const $ = id => document.getElementById(id), stage=$('stage'), ctx=stage.getContext('2d');
const source=JSON.parse($('manifest').textContent), signature='__HASH__', key='rm2027-review12-'+signature;
const byID=new Map(source.map((r,i)=>[r.id,i]));
const fileName=path=>path.split('/').pop();
const kindName=k=>k==='blender'?'Blender 合成':'实拍';
const W=1920,H=1080, labels=['红 1','红 3','红 4','红 7','蓝 1','蓝 3','蓝 4','蓝 7','红方基地','红方前哨站','蓝方基地','蓝方前哨站'];
const states={pending:'待审阅',approved:'已通过',flagged:'有疑问'}, corners=['左上','右上','右下','左下'];
const copy=o=>JSON.parse(JSON.stringify(o)), extent=(n,a,b)=>Math.max(a,Math.min(b,n));
const blank=r=>({...r,objects:copy(r.objects),review_status:'pending',review_note:'',edited:false});
let rows=source.map(blank), idx=0, sel=0, back=[], draft=null;
let img=null, scale=1,cx=W/2,cy=H/2, view='detail', hidden=false, hold=false, drag=null, flashTimer;
const row=()=>rows[idx], obj=()=>row().objects[sel], ready=()=>stage.dataset.ready==='yes';
const classLabel=c=>labels[c]+(c<8?' 号':'');
for(const [i,n] of labels.entries()) for(const id of ['category','classFilter']) $(id).add(new Option(classLabel(i),i));
const splitName=s=>({train:'训练',val:'验证',test:'测试'})[s]||s;
for(const s of new Set(source.map(r=>r.split))) $('split').add(new Option(splitName(s),s));
function hint(msg,permanent=false){
  clearTimeout(flashTimer);
  $('hint').textContent=msg; $('hint').hidden=!msg;
  if(msg&&!permanent) flashTimer=setTimeout(()=>{$('hint').hidden=true},2200);
}
function valid(q){
  return Array.isArray(q)&&q.length===4&&q.every((a,i)=>{
    const b=q[(i+1)%4],c=q[(i+2)%4];
    return Array.isArray(a)&&a.length===2&&a.every(Number.isFinite)&&a[0]>=0&&a[0]<W&&a[1]>=0&&a[1]<H&&
      (b[0]-a[0])*(c[1]-b[1])>(b[1]-a[1])*(c[0]-b[0])
  })&&q[0][0]<q[1][0]&&q[3][0]<q[2][0]&&q[0][1]<q[3][1]&&q[1][1]<q[2][1]&&
     Math.abs(q[0][1]-q[1][1])+Math.abs(q[2][1]-q[3][1])<q[3][1]-q[0][1]+q[2][1]-q[1][1];
}
// Store only changed objects. A normal approval occupies only an ID and a status.
let db=null, pending=0, failed=false, loading=true;
const dirty=r=>r.edited||r.review_status!=='pending'||r.review_note!=='';
function statusText(){
  $('save').className=failed?'error':'';
  $('save').textContent=failed?'保存失败，请导出变更':pending?'保存中…':'本机已保存';
}
function patchOf(i){
  const r=rows[i];
  if(!dirty(r))return null;
  const patch={id:r.id};
  if(r.edited)patch.objects=r.objects;
  if(r.review_note)patch.note=r.review_note;
  if(r.review_status!=='pending')patch.status=r.review_status;
  return patch;
}
function applyPatch(i,patch){
  const r=source[i], objects=patch.objects??r.objects;
  if(!Object.hasOwn(states,patch.status??'pending')||!Array.isArray(objects)||
     !objects.every(o=>Number.isInteger(o.cls)&&labels[o.cls]&&valid(o.q)))throw Error('标注无效');
  return {...r,objects:copy(objects),review_note:String(patch.note??''),review_status:patch.status??'pending',
          edited:!!patch.objects&&JSON.stringify(objects)!==JSON.stringify(r.objects)};
}
function save(indices=[idx],replace=false){
  if(loading)return;
  const patches=indices.map(i=>[rows[i].id,patchOf(i)]);
  try{
    if(db){
      const tx=db.transaction('changes','readwrite'), store=tx.objectStore('changes');
      pending++;
      tx.oncomplete=()=>{pending--;statusText()};
      tx.onabort=()=>{pending--;failed=true;statusText()};
      if(replace)store.clear();
      for(const [id,p] of patches)if(p)store.put(p);else if(!replace)store.delete(id);
    }else{
      // Fallback for browsers that forbid IndexedDB on file URLs.
      if(replace)for(const k of Object.keys(localStorage))if(k.startsWith(key+'/edit/'))localStorage.removeItem(k);
      for(const [id,p] of patches){
        const k=key+'/edit/'+id;
        if(p)localStorage.setItem(k,JSON.stringify(p));else localStorage.removeItem(k);
      }
    }
  }catch(e){failed=true}
  statusText();
}
function openStore(){
  return new Promise((resolve,reject)=>{
    const request=indexedDB.open(key,1);
    request.onupgradeneeded=()=>request.result.createObjectStore('changes',{keyPath:'id'});
    request.onsuccess=()=>resolve(request.result);
    request.onerror=()=>reject(request.error);
    request.onblocked=()=>reject(Error('存储已锁定'));
  });
}
async function openReview(){
  let saved=[];
  try{
    try{db=await openStore()}catch(e){db=null}
    if(db){
      saved=await new Promise((resolve,reject)=>{
        const req=db.transaction('changes').objectStore('changes').getAll();
        req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);
      });
    }else{
      saved=Object.keys(localStorage).filter(k=>k.startsWith(key+'/edit/')).map(k=>JSON.parse(localStorage.getItem(k)));
    }
    for(const p of saved){
      const i=byID.get(p.id);
      if(i!==undefined)rows[i]=applyPatch(i,p);
    }
    idx=byID.get(Number(localStorage.getItem(key+'/cursor')))??0;
  }catch(e){failed=true}
  loading=false;document.body.classList.remove('loading');statusText();goto(idx);
}
function matches(){
  const kind=$('kind').value,focus=$('focus').value,state=$('status').value, category=$('classFilter').value,split=$('split').value;
  return rows.map((r,i)=>i).filter(i=>{
    const r=rows[i];
    if(kind&&r.kind!==kind)return false;
    const origin=source[i];
    if(focus==='different'&&!origin.objects.some(o=>Number.isInteger(o.raw_class)&&o.raw_class!==o.cls))return false;
    if(focus==='multi'&&r.objects.length<2)return false;
    if(focus==='mixed'&&!r.objects.some(o=>o.cls!==r.objects[0].cls))return false;
    if(focus==='empty'&&r.objects.length)return false;
    if(focus==='far'&&(r.kind!=='real'||!(r.source.includes('距离≈5m')||fileName(r.file).startsWith('5'))))return false;
    return (!state||(state==='edited'?r.edited:r.review_status===state))&&
           (!category||r.objects.some(o=>o.cls===Number(category)))&&(!split||r.split===split);
  });
}
function progress(){
  const n=rows.filter(r=>r.review_status!=='pending').length,k=rows.filter(r=>r.review_status==='flagged').length;
  $('progress').textContent='已审 '+n+' / '+rows.length+' · 存疑 '+k;
  $('bar').style.width=100*n/rows.length+'%';
  const set=matches();
  $('match').textContent=set.length+' 张'+(set.includes(idx)?'':' · 当前不在筛选内');
  $('prev').disabled=!set.some(i=>i<idx); $('next').disabled=!set.some(i=>i>idx);
}
function metadata(){
  const r=row(),o=obj();
  $('jump').value=r.id;
  $('frame').textContent=r.kind==='blender'?'场景名称':'源视频';
  $('source').textContent=r.source;
  $('name').textContent='样本 '+String(r.id).padStart(5,'0')+(Number.isFinite(r.time_s)?' · '+r.time_s.toFixed(3)+' 秒':'');
  $('desc').textContent=kindName(r.kind)+' · '+splitName(r.split)+'集';
  $('badge').textContent=states[r.review_status];
  $('badge').style.color={approved:'var(--mint)',flagged:'var(--sun)'}[r.review_status]||'';
  $('edited').textContent=r.edited?'已修改':'';
  $('count').textContent='装甲板 · '+r.objects.length;
  $('items').replaceChildren();
  r.objects.forEach((v,i)=>{
    const btn=document.createElement('button'),dot=document.createElement('i');
    dot.className=(v.cls>=4&&v.cls<8||v.cls>=10)?'blue':'';btn.append(dot,document.createTextNode((i+1)+' / '+classLabel(v.cls)));
    if(i===sel) btn.className='on';
    if(Number.isInteger(v.raw_class)&&v.raw_class!==v.cls){btn.title='教师初判 '+labels[v.raw_class];btn.append(document.createTextNode(' *'))}
    btn.onclick=()=>{cancel();sel=i;metadata();fit('one')};
    $('items').append(btn);
  });
  $('category').disabled=$('remove').disabled=!o||!!draft;
  $('category').value=o?o.cls:''; $('undo').disabled=!back.length;
  $('add').textContent=draft?'取消添加':'＋ 添加目标';
  $('add').disabled=!ready();$('pass').disabled=!ready()||!!draft;
  $('flag').disabled=!!draft;
  $('teacher').textContent=r.kind==='blender'?'合成场景 · 不使用实拍教师分数':o&&Number.isFinite(o.teacher)?'DINOv3 几何一致性 '+o.teacher.toFixed(3)+(labels[o.raw_class]?' · 教师初判 '+labels[o.raw_class]:''):(o?'无教师分数':'尚无目标');
  coords();progress();
}
function coords(){
  $('coords').replaceChildren();
  if(!obj())return;
  obj().q.forEach(([x,y],i)=>{
    const s=document.createElement('span');
    s.textContent=(i+1)+' '+corners[i]+' '+x.toFixed(1)+','+y.toFixed(1);
    $('coords').append(s)
  });
}
function undoMark(){
  back.push({data:copy(row()),sel});
  if(back.length>80)back.shift();
}
function changed(){
  row().edited=JSON.stringify(row().objects)!==JSON.stringify(source[idx].objects);
  row().review_status='pending';
  save();metadata();draw()
}
function cancel(){
  if(drag?.q){obj().q=drag.q;back.pop()}
  draft=null;drag=null;stage.style.cursor='grab';hint('');metadata();draw();
}
function goto(i,notice=''){
  if(i<0||i>=rows.length)return;
  cancel();back=[];idx=i;sel=0;hidden=false;hold=false;
  $('note').value=row().review_note;
  const image=new Image();img=image;stage.dataset.ready='no';hint('载入中…',true);
  image.onload=()=>{
    if(image!==img)return;
    if(img.naturalWidth!==W||img.naturalHeight!==H){hint('图片尺寸与标注不匹配，已停用编辑',true);return}
    stage.dataset.ready='yes';hint(notice);fit('detail');metadata();
  };
  image.onerror=()=>{if(image===img)hint('图片未加载，请检查同目录的 images 文件夹',true)};
  image.src=row().file.split('/').map(encodeURIComponent).join('/');
  try{localStorage.setItem(key+'/cursor',String(row().id))}catch(e){failed=true;statusText()}
  metadata();draw();
}
function move(step,after=false){
  const set=matches();
  let i=step>0?set.find(k=>k>idx):set.findLast(k=>k<idx);
  if(i===undefined&&after)i=set.find(k=>k!==idx&&rows[k].review_status==='pending');
  if(i!==undefined)goto(i);
  else if(after)hint('本组审阅已到末尾，可切换筛选或导出 JSON');
}
function mark(value){
  if(draft||drag||(!ready()&&value==='approved'))return;
  if(value==='approved'&&!row().objects.every(o=>valid(o.q))){hint('请检查四角顺序');return}
  row().review_status=value;save();metadata();move(1,true);
}
const fitScale=()=>Math.min(stage.clientWidth/W,stage.clientHeight/H);
function fit(which){
  view=which;
  const objs=which==='one'&&obj()?[obj()]:row().objects;
  if(which==='whole'||!objs.length){scale=fitScale();cx=W/2;cy=H/2;view='whole'}
  else{
    const q=objs.flatMap(o=>o.q),x=q.map(p=>p[0]),y=q.map(p=>p[1]);
    const x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y);
    cx=(x0+x1)/2;cy=(y0+y1)/2;
    const pad=which==='one'?35:Math.max(54,(y1-y0)*.72);
    scale=Math.max(fitScale(),Math.min(12,stage.clientWidth/(x1-x0+pad*2),stage.clientHeight/(y1-y0+pad*2)));
  }
  draw();
}
function screen([x,y]){return [(x-cx)*scale+stage.clientWidth/2,(y-cy)*scale+stage.clientHeight/2]}
function pixel([x,y]){return [cx+(x-stage.clientWidth/2)/scale,cy+(y-stage.clientHeight/2)/scale]}
function mouse(e){const r=stage.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
function clip(p){return p.map((n,i)=>extent(Math.round(n*10)/10,0,(i?H:W)-.1))}
function stroke(q,active,color,num){
  const pts=q.map(screen);
  ctx.beginPath();
  for(const [x,y] of pts)ctx.lineTo(x,y);
  if(pts.length===4)ctx.closePath();
  ctx.strokeStyle='#08120ea6';ctx.lineWidth=3.2;ctx.stroke();ctx.strokeStyle=color;ctx.lineWidth=1.35;ctx.stroke();
  const size=scale>.85?5:3;
  ctx.font='bold 12px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
  pts.forEach(([x,y],i)=>{
    ctx.beginPath();ctx.arc(x,y,size,0,2*Math.PI);ctx.fillStyle=i===0?'#64ffd2':'#ffeaae';ctx.fill();
    ctx.lineWidth=1.5;ctx.strokeStyle='#0c1a22';ctx.stroke();
    if(active&&scale>.85){
      const tx=x+(i===0||i===3?-14:14),ty=y+(i<2?-13:13);
      ctx.fillStyle='#0d1621';ctx.fillRect(tx-8,ty-8,16,16);ctx.fillStyle='#fff';ctx.fillText(i+1,tx,ty)
    }
  });
  if(num&&scale>.65){
    const x=pts.reduce((s,p)=>s+p[0],0)/4,y=Math.min(...pts.map(p=>p[1]))-27;
    ctx.fillStyle='#12181ee6';const width=Math.ceil(ctx.measureText(num).width)+16;ctx.fillRect(x-width/2,y-10,width,20);
    ctx.fillStyle=color;ctx.fillText(num,x,y);
  }
}
function draw(){
  const w=stage.clientWidth,h=stage.clientHeight,dpr=window.devicePixelRatio||1;
  const bw=Math.round(w*dpr),bh=Math.round(h*dpr);
  if(stage.width!==bw||stage.height!==bh){stage.width=bw;stage.height=bh}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  $('zoom').textContent=Math.round(scale*100)+'%';$('hide').textContent=hidden?'显示标注':'隐藏标注';
  $('whole').classList.toggle('on',view==='whole');$('detail').classList.toggle('on',view==='detail'||view==='one');
  if(!ready())return;
  ctx.drawImage(img,...screen([0,0]),W*scale,H*scale);
  if(hidden||hold)return;
  row().objects.forEach((o,i)=>stroke(o.q,i===sel,i===sel?'#69ffcf':'#ffd770',(i+1)+' · '+labels[o.cls]));
  if(draft?.length)stroke(draft,true,'#ffc364');
}
function hit(p){
  let out=null,d=15;
  row().objects.forEach((o,i)=>o.q.forEach((q,j)=>{
    const a=screen(q),r=Math.hypot(a[0]-p[0],a[1]-p[1]);
    if(r<d){out={i,j};d=r}
  }));return out;
}
stage.onpointerdown=e=>{
  if(!ready()||hold||e.button!==0||drag)return;
  const p=mouse(e),a=pixel(p);document.activeElement.blur();
  if(draft){
    if(a[0]<0||a[1]<0||a[0]>=W||a[1]>=H)return;
    draft.push(clip(a));
    if(draft.length===4){
      if(!valid(draft)){draft=[];hint('四角顺序有误，请从左上重新点选',true);draw();return}
      undoMark();const cls=obj()?.cls??source[idx].objects[0]?.cls??0;
      row().objects.push({cls,q:draft,teacher:null});sel=row().objects.length-1;
      draft=null;stage.style.cursor='grab';changed();hint('已添加目标，请核对类别');return
    }
    draw();hint('点选'+corners[draft.length]+'角 · Esc 取消',true);return
  }
  const target=hidden?null:hit(p);
  stage.setPointerCapture(e.pointerId);
  if(target){sel=target.i;undoMark();drag={j:target.j,q:copy(obj().q)};metadata();draw()}
  else{drag={cx,cy,p};stage.style.cursor='grabbing'}
};
stage.onpointermove=e=>{
  const p=mouse(e);
  if(!drag){stage.style.cursor=draft?'crosshair':(!hidden&&hit(p))?'move':'grab';return}
  if(drag.q){obj().q[drag.j]=clip(pixel(p));coords()}
  else{cx=extent(drag.cx-(p[0]-drag.p[0])/scale,0,W);cy=extent(drag.cy-(p[1]-drag.p[1])/scale,0,H);view='custom'}
  draw();
};
stage.onpointerup=()=>{
  if(!drag)return;
  const d=drag;drag=null;stage.style.cursor='grab';
  if(!d.q)return;
  if(!valid(obj().q)||JSON.stringify(obj().q)===JSON.stringify(d.q)){
    if(!valid(obj().q))hint('角点不能交叉或颠倒，已恢复');
    obj().q=d.q;back.pop();metadata();draw()
  }else changed();
};
stage.onpointercancel=cancel;
stage.onwheel=e=>{
  e.preventDefault();if(!ready()||drag)return;
  const p=mouse(e),a=pixel(p);
  scale=extent(scale*Math.exp(-e.deltaY*.002),fitScale(),20);
  const b=pixel(p);cx=extent(cx+a[0]-b[0],0,W);cy=extent(cy+a[1]-b[1],0,H);
  view='custom';if(scale===fitScale())fit('whole');else draw();
};
$('whole').onclick=()=>fit('whole');$('detail').onclick=()=>fit('detail');
$('hide').onclick=()=>{if(!draft){hidden=!hidden;draw()}};
$('add').onclick=()=>{
  if(draft){cancel();return}
  hidden=false;draft=[];stage.style.cursor='crosshair';hint('依次点左上、右上、右下、左下 · Esc 取消',true);metadata();draw();
};
$('remove').onclick=()=>{
  if(obj()&&confirm('确定删除选中的装甲板？')){undoMark();row().objects.splice(sel,1);sel=Math.max(0,sel-1);changed()}
};
$('category').onchange=e=>{if(obj()){undoMark();obj().cls=Number(e.target.value);changed()}e.target.blur()};
$('undo').onclick=()=>{
  cancel();if(!back.length)return;
  const previous=back.pop(),note=row().review_note;sel=previous.sel;rows[idx]=previous.data;row().review_note=note;save();metadata();draw()
};
$('reset').onclick=()=>{
  if(confirm('恢复本张原始标注并重置为待审阅？')){cancel();undoMark();row().objects=copy(source[idx].objects);sel=0;changed();fit('detail')}
};
$('note').oninput=e=>{row().review_note=e.target.value;save()};
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
$('pass').onclick=()=>mark('approved');$('flag').onclick=()=>mark('flagged');
$('jump').onchange=e=>{
  const i=byID.get(Number(e.target.value));
  if(i===undefined){e.target.value=row().id;hint('找不到该编号')}else goto(i)
};
$('jump').onkeydown=e=>{if(e.key==='Enter')e.target.blur()};
for(const id of ['status','classFilter','kind','split','focus']) $(id).onchange=e=>{
  e.target.blur();const set=matches();
  if(set.length)goto(set[0]);else{progress();hint('暂无匹配项，当前图片保留')}
};
$('clear').onclick=()=>{for(const id of ['status','classFilter','kind','split','focus'])$(id).value='';progress();hint('')};
function download(onlyChanges){
  if(draft||drag){hint('请先完成当前标注，或按 Esc 取消');return}
  const data=onlyChanges?{schema:'rm2027.review.v1',dataset:signature,rows:rows.filter(dirty)}:rows;
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json;charset=utf-8'}));
  a.download='RM2027_'+(onlyChanges?'changes':'review')+'_'+Date.now()+'.json';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
$('export').onclick=()=>download(false);
$('changes').onclick=()=>download(true);
$('import').onclick=()=>$('load').click();
function legacyMatch(r,v){
  if(r.kind!=='real'||v.id!==r.id||v.id>500||r.source!==v.source||!Number.isFinite(r.time_s)||r.time_s!==v.time_s)return false;
  const name=fileName(r.file);
  if(!name.startsWith('rm27_'))return v.file==='images/'+name;
  if(r.file!=='images/'+r.split+'/rm27_'+String(r.id).padStart(5,'0')+'.jpg')return false;
  // The original sampler used 4 Hz, with presentation times at the center of each slot.
  const slot=r.time_s*4-.5, parts=r.source.match(/距离≈([235])m[^/]*\/(红|蓝)方\/([1347])号\/([1-4])\.mp4$/);
  if(!parts||!Number.isInteger(slot)||slot<0||slot>9999)return false;
  const [,distance,color,number,clip]=parts;
  const code=distance+(color==='红'?'r':'b')+number+'_'+clip+'_'+String(slot).padStart(4,'0');
  return v.file==='images/'+code+'.jpg';
}
function checkImport(data){
  const delta=!Array.isArray(data);
  if(delta&&(data?.schema!=='rm2027.review.v1'||data.dataset!==signature||!Array.isArray(data.rows)))throw Error();
  const incoming=delta?data.rows:data;
  const legacy=!delta&&incoming.length>0&&incoming.length<=500&&incoming.every(v=>!('kind' in v));
  const full=!delta&&!legacy;
  if(full&&incoming.length!==source.length)throw Error();
  const updates=new Map(), seen=new Set();
  for(const v of incoming){
    const i=byID.get(v.id),r=source[i];
    if(!r||seen.has(i)||!Object.hasOwn(states,v.review_status)||!Array.isArray(v.objects))throw Error();
    seen.add(i);
    if(legacy){
      if(!legacyMatch(r,v))throw Error();
      if(v.review_status==='pending'&&!v.edited&&!v.review_note)continue;
    }else if(v.file!==r.file||v.kind!==r.kind||r.source!==v.source||r.time_s!==v.time_s)throw Error();
    const objects=legacy&&!v.edited?r.objects:v.objects;
    updates.set(i,applyPatch(i,{objects,note:v.review_note,status:v.review_status}));
  }
  return {updates,full};
}
$('load').onchange=async e=>{
  try{
    const file=e.target.files[0];if(!file)return;
    const {updates,full}=checkImport(JSON.parse(await file.text()));
    if(!updates.size){hint('没有可导入的改动');return}
    const explain=full?'将替换本批全部审阅进度。':'将更新对应样本，其余进度不变。';
    if(!confirm('确认导入 '+updates.size+' 张记录？'+explain))return;
    cancel();for(const [i,r] of updates)rows[i]=r;
    save([...updates.keys()],full);$('clear').click();
    goto(Math.max(0,rows.findIndex(r=>r.review_status==='pending')),'已导入 '+updates.size+' 张记录');
  }catch(err){hint('导入失败，请核对批次、图片和标注格式')}finally{e.target.value=''}
};
window.addEventListener('keydown',e=>{
  if(loading)return;
  if(e.key==='Escape'){cancel();document.activeElement.blur();return}
  if(e.ctrlKey||e.metaKey||e.altKey||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||drag)return;
  if(e.code==='Space'){e.preventDefault();hold=true;draw();return}
  if(e.repeat||draft)return;
  const fn={ArrowLeft:()=>move(-1),ArrowRight:()=>move(1),a:()=>mark('approved'),s:()=>mark('flagged'),z:()=>fit(view==='whole'?'detail':'whole')}[e.key.length===1?e.key.toLowerCase():e.key];
  if(fn){e.preventDefault();fn()}
});
window.addEventListener('keyup',e=>{if(e.code==='Space'){hold=false;draw()}});
window.addEventListener('blur',()=>{hold=false;draw()});
new ResizeObserver(()=>view==='custom'?draw():fit(view)).observe(stage);
openReview();
</script>
</body></html>
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='目录中应包含 manifest.json 和 images')
    print(build(parser.parse_args().root))
