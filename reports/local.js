'use strict';
const reports = {
  offers: ['SM 오퍼 비교', '계약 조건', '#d62647'],
  gap: ['China · NEA 갭 분석', '가격 기준', '#2674dc'],
  supply: ['2027 SM 수급 시뮬레이션', '수급 계획', '#16795d']
};
const $ = id => document.getElementById(id);
const encoder = new TextEncoder();
let db, key, selected, original, importing;
const fail = error => { $('error').textContent = error.message; };
function database() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open('sm-contract-pages', 1);
    req.onupgradeneeded = () => req.result.createObjectStore('files');
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
function record(id, value) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('files', value === undefined ? 'readonly' : 'readwrite');
    const store = tx.objectStore('files');
    const req = value === undefined ? store.get(id) : store.put(value, id);
    tx.oncomplete = () => resolve(req.result);
    tx.onabort = () => reject(tx.error || Error('저장 실패'));
  });
}
async function storeHtml(id, html) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const data = await crypto.subtle.encrypt({name:'AES-GCM',iv}, key, encoder.encode(html));
  await record(id, {iv, data});
}
$('loginForm').onsubmit = async event => {
  event.preventDefault();
  const password = $('password').value;
  try {
    const material = await crypto.subtle.importKey('raw', encoder.encode(password), 'PBKDF2', false, ['deriveBits']);
    const bits = await crypto.subtle.deriveBits({name:'PBKDF2',salt:encoder.encode('contract-report-pages-v1'),iterations:210000,hash:'SHA-256'},material,512);
    const bytes = new Uint8Array(bits);
    const check = Array.from(bytes.slice(0,32), b=>b.toString(16).padStart(2,'0')).join('');
    if (check !== '6eeaeb4eb6053dba143b1ea5a990597ff2e314272243afda97da2ae5660c8bb4') throw Error('비밀번호가 일치하지 않습니다.');
    key = await crypto.subtle.importKey('raw', bytes.slice(32), 'AES-GCM', false, ['encrypt','decrypt']);
    db = await database();
    $('password').value = ''; $('login').hidden = true; $('app').hidden = false;
    const id = new URL(location.href).searchParams.get('report');
    if (Object.hasOwn(reports,id)) await openReport(id);
  } catch(error) { $('loginError').textContent = error.message; }
};
for (const [id, [title, tag, color]] of Object.entries(reports)) {
  const card = document.createElement('article');
  card.className='card'; card.style.setProperty('--color',color);
  card.innerHTML='<div class="accent"></div><div class="cardmain"><div class="tag"></div><h2></h2></div><footer><button>HTML 가져오기</button><button class="primary">열기</button></footer>';
  card.querySelector('h2').textContent=title; card.querySelector('.tag').textContent=tag;
  const [pick,open]=card.querySelectorAll('button');
  pick.onclick=()=>pickFile(id); open.onclick=()=>openReport(id).catch(fail);
  $('cards').append(card);
}
function pickFile(id) { importing=id; $('file').value=''; $('file').click(); }
function marker(id) { return id==='supply'?'savedState':'embState'; }
$('file').onchange=async()=>{
  try {
    const file=$('file').files[0]; if(!file)return;
    const id=importing, html=await file.text();
    const doc=new DOMParser().parseFromString(html,'text/html');
    if(!doc.getElementById(marker(id))) throw Error('선택한 보고서의 저장용 HTML 파일을 확인하세요.');
    if(await record(id) && !confirm('이 기기의 기존 저장본을 선택한 HTML로 교체할까요?')) return;
    await storeHtml(id,html); await openReport(id);
  } catch(error){fail(error);}
};
async function openReport(id) {
  const data=await record(id);
  if(!data){$('error').textContent=reports[id][0]+'의 HTML 백업 파일을 선택하세요.'; pickFile(id);return;}
  original=new TextDecoder().decode(await crypto.subtle.decrypt({name:'AES-GCM',iv:data.iv},key,data.data));
  selected=id; $('title').textContent=reports[id][0]; $('error').textContent=''; $('message').textContent='';
  $('home').hidden=true; $('workarea').hidden=false;
  const doc=new DOMParser().parseFromString(original,'text/html');
  const script=doc.createElement('script');
  script.textContent='('+installEditor.toString()+')('+JSON.stringify(location.origin)+')';
  doc.head.prepend(script);
  $('viewer').srcdoc='<!doctype html>'+doc.documentElement.outerHTML;
}
function installEditor(owner) {
  const values=new Map();
  Object.defineProperty(window,'localStorage',{value:{getItem:k=>values.get(k)??null,setItem:(k,v)=>values.set(k,String(v)),removeItem:k=>values.delete(k),clear:()=>values.clear()}});
  addEventListener('message',event=>{
    if(event.source!==parent || event.origin!==owner || event.data?.type!=='snapshot')return;
    try {
      if(typeof flushEditing==='function')flushEditing();
      document.activeElement?.blur();
      const state=typeof stateObj==='function'?stateObj():snapshot();
      parent.postMessage({type:'state',state,action:event.data.action},owner);
    } catch {parent.postMessage({type:'error'},owner);}
  });
}
for(const action of ['persist','backup']) $(action).onclick=()=>$('viewer').contentWindow.postMessage({type:'snapshot',action},'*');
addEventListener('message',async event=>{
  if(!selected || event.source!==$('viewer').contentWindow || event.origin!=='null')return;
  try {
    if(event.data?.type==='error')throw Error('보고서의 저장 데이터를 읽지 못했습니다.');
    if(event.data?.type!=='state')return;
    const id=selected, doc=new DOMParser().parseFromString(original,'text/html');
    doc.getElementById(marker(id)).textContent=JSON.stringify(event.data.state).replaceAll('<','\\u003c');
    const html='<!doctype html>'+doc.documentElement.outerHTML;
    await storeHtml(id,html);
    if(selected===id){original=html; $('message').textContent='이 기기에 저장 완료';}
    if(event.data.action==='backup'){
      const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([html],{type:'text/html'}));a.download=reports[id][0]+'.html';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    }
  } catch(error){fail(error);}
});
$('back').onclick=()=>{selected=null;original=null;$('viewer').removeAttribute('srcdoc');$('home').hidden=false;$('workarea').hidden=true;};
$('lock').onclick=()=>location.reload();
addEventListener('pageshow',e=>{if(e.persisted)location.reload();});
