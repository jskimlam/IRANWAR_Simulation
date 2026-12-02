import assert from 'node:assert/strict';
import {Script} from 'node:vm';
import {setup} from './support.mjs';
const {worker,env,password,originals}=await setup(process.argv[2]);let token='';
const call=(path,method='GET',body,origin='https://test.local')=>worker.fetch(new Request('https://test.local'+path,{method,headers:{Origin:origin,Cookie:token,'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)}),env);
assert.equal((await call('/api/reports')).status,401);
assert.equal((await call('/report/offers')).status,401);
assert.equal((await call('/api/login','POST',{password},'https://evil.local')).status,403);
assert.equal((await call('/api/login','POST',{password:'incorrect'})).status,401);
let r=await call('/api/login','POST',{password});assert.equal(r.status,200);token=r.headers.get('set-cookie').split(';')[0];assert.match(r.headers.get('set-cookie'),/HttpOnly; Secure/);
assert.equal((await (await call('/api/reports')).json()).length,3);
for(const id of ['offers','gap','supply']){
 const html=await (await call('/report/'+id)).text();assert.match(html,/window.__REPORT/);
 for(const match of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)){if(!match[1].includes('application/json'))new Script(match[2],{filename:id});}
 const marker=id==='supply'?'savedState':'embState';let state=JSON.parse(originals[id].match(new RegExp('<script id="'+marker+'" type="application/json">([\\s\\S]*?)<\\/script>'))[1]);
 if(!state)state={app:id==='gap'?'smcnna1':'smcmp10',data:{},texts:{test:'cross-device verification'},style:{},cur:0};
 r=await call('/api/state/'+id,'PUT',{etag:null,state});assert.equal(r.status,200);const save=await r.json();
 assert.equal((await call('/api/state/'+id,'PUT',{etag:null,state})).status,409);
 const restored=await (await call('/report/'+id)).text();assert.ok(restored.includes(save.etag));
 const downloaded=await (await call('/api/download/'+id)).text();assert.ok(!downloaded.includes('contract-save'));assert.ok(!downloaded.includes('window.__REPORT'));
 const next=await call('/api/state/'+id,'PUT',{etag:save.etag,state});assert.equal(next.status,200);
}
assert.equal((await call('/api/state/gap','PUT',{etag:null,state:{}})).status,400);
assert.equal((await call('/api/password','POST',{current:'wrong',next:'NewPassword1234'})).status,403);
r=await call('/api/password','POST',{current:password,next:'NewPassword1234'});assert.equal(r.status,200);const newCookie=r.headers.get('set-cookie').split(';')[0];assert.equal((await call('/api/reports')).status,401);token=newCookie;assert.equal((await call('/api/reports')).status,200);assert.equal((await call('/api/login','POST',{password})).status,401);assert.equal((await call('/api/login','POST',{password:'NewPassword1234'})).status,200);
for(let i=0;i<8;i++)await call('/api/login','POST',{password:'bad'});assert.equal((await call('/api/login','POST',{password:'bad'})).status,429);
console.log('PASS: auth, CSRF, encrypted templates, all inline scripts, saves, restore, conflict, downloads, password rotation, session revocation, throttling');
