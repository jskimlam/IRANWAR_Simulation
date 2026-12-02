let onlineEtag=window.__REPORT.etag, onlineDirty=false, saving=false;
const currentState=()=>typeof stateObj==='function'?stateObj():snapshot();
let savedFingerprint='';
function fingerprint(){const s=currentState();delete s.savedAt;delete s.ts;delete s.cur;return JSON.stringify(s);}
function reportStatus(message,error=false){if(parent!==window)parent.postMessage({type:'contract-status',id:window.__REPORT.id,message,error,dirty:onlineDirty},location.origin);}
async function onlineSave(){
 if(saving)throw new Error('저장 중입니다. 잠시 기다려주세요.');
 if(typeof flushEditing==='function')flushEditing();
 if(document.activeElement&&document.activeElement!==document.body)document.activeElement.blur();
 saving=true;reportStatus('온라인 저장 중…');const snapshotFingerprint=fingerprint();
 try{const r=await fetch('/api/state/'+window.__REPORT.id,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({etag:onlineEtag,state:currentState()})});const b=await r.json();if(!r.ok)throw new Error(b.error||'저장 실패');onlineEtag=b.etag;savedFingerprint=snapshotFingerprint;onlineDirty=fingerprint()!==savedFingerprint;reportStatus('온라인 저장 완료 · '+new Date(b.updatedAt).toLocaleString('ko-KR'));return b;
 }catch(e){reportStatus(e.message,true);throw e;}finally{saving=false;}
}
async function saveHtml(){try{await onlineSave();location.href='/api/download/'+window.__REPORT.id;}catch(e){alert(e.message);}}
window.addEventListener('DOMContentLoaded',()=>{
 try{savedFingerprint=fingerprint();const btn=document.getElementById('bSaveHtml');if(btn)btn.textContent='온라인 저장 + HTML';
 document.addEventListener('input',()=>{onlineDirty=true;reportStatus('미저장 변경사항 있음');},true);
 document.addEventListener('change',()=>{onlineDirty=true;reportStatus('미저장 변경사항 있음');},true);
 setInterval(()=>{try{const dirty=fingerprint()!==savedFingerprint;if(dirty!==onlineDirty){onlineDirty=dirty;reportStatus(dirty?'미저장 변경사항 있음':'저장된 상태');}}catch{}},1500);
 reportStatus(window.__REPORT.updatedAt?'저장본 · '+new Date(window.__REPORT.updatedAt).toLocaleString('ko-KR'):'첨부 원본 · 온라인 저장 대기');
 }catch(e){reportStatus('보고서를 시작하지 못했습니다: '+e.message,true);}
});
window.addEventListener('message',async e=>{if(e.origin!==location.origin||e.source!==parent)return;if(e.data?.type==='contract-save'){try{await onlineSave();}catch{}}if(e.data?.type==='contract-backup'){downloadHtml();}});
window.addEventListener('beforeunload',e=>{if(onlineDirty){e.preventDefault();e.returnValue='';}});
