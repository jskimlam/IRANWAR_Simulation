const REPORTS=[{id:'offers',title:'SM 오퍼 비교',sub:'사내이체 · YNCC · 아사히 · 스미토모 · Tricon',tag:'계약 조건',color:'#d62647'},{id:'gap',title:'China · NEA 갭 분석',sub:'2022–2026 · Platts vs ICIS',tag:'가격 기준',color:'#2674dc'},{id:'supply',title:'2027 SM 수급 시뮬레이션',sub:'월별 수요 · 공급 · 재고 계획',tag:'수급 계획',color:'#16795d'}];
const enc=new TextEncoder(), dec=new TextDecoder(), cache=new Map();
const hex=b=>Array.from(new Uint8Array(b),x=>x.toString(16).padStart(2,'0')).join('');
const un64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function hash(password,salt){const key=await crypto.subtle.importKey('raw',enc.encode(password),'PBKDF2',false,['deriveBits']);return hex(await crypto.subtle.deriveBits({name:'PBKDF2',salt:enc.encode(salt),iterations:100000,hash:'SHA-256'},key,256));}
async function sign(data,secret){const key=await crypto.subtle.importKey('raw',enc.encode(secret),{name:'HMAC',hash:'SHA-256'},false,['sign']);return hex(await crypto.subtle.sign('HMAC',key,enc.encode(data)));}
function equal(a,b){if(typeof a!=='string'||typeof b!=='string'||a.length!==b.length)return false;let n=0;for(let i=0;i<a.length;i++)n|=a.charCodeAt(i)^b.charCodeAt(i);return n===0;}
function response(body,status=200,type='application/json',extra={}){return new Response(type==='application/json'?JSON.stringify(body):body,{status,headers:{'Content-Type':type+'; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'same-origin','X-Frame-Options':'SAMEORIGIN',...extra}});}
const err=(message,status)=>response({error:message},status);
async function authRecord(env){const o=await env.BUCKET.get('auth/current');return o?{...await o.json(),etag:o.etag}:{...JSON.parse(env.INITIAL_AUTH),etag:null};}
async function session(req,env,auth){const t=(req.headers.get('Cookie')||'').match(/(?:^|;\s*)sm_session=([^;]+)/)?.[1];if(!t)return false;const [expiry,version,signature]=t.split('.');return Number(expiry)>Date.now()&&version===auth.version&&equal(signature,await sign(expiry+'.'+version,env.SESSION_SECRET));}
async function cookie(env,auth){const base=(Date.now()+12*3600000)+'.'+auth.version;return 'sm_session='+base+'.'+await sign(base,env.SESSION_SECRET)+'; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age=43200';}
async function source(id,env){if(!cache.has(id)){const a=SEEDS[id],key=await crypto.subtle.importKey('raw',un64(env.CONTENT_KEY),'AES-GCM',false,['decrypt']);const z=await crypto.subtle.decrypt({name:'AES-GCM',iv:un64(a.iv)},key,un64(a.data));cache.set(id,await new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream('gzip'))).text());}return cache.get(id);}
function validState(id,s){if(!s||typeof s!=='object'||Array.isArray(s))return false;if(id==='supply')return Array.isArray(s.cases)&&s.cases.length===2&&s.cases.every(c=>c&&['usage','domestic','deepsea','undecided','plan','std'].every(k=>Array.isArray(c[k])&&c[k].length===12)&&Array.isArray(c.vendors)&&c.vendors.every(v=>Array.isArray(v.vol)&&v.vol.length===12));return s.app===(id==='gap'?'smcnna1':'smcmp10')&&s.data&&typeof s.data==='object';}
async function json(req){const txt=await req.text();if(txt.length>2_000_000)throw new Error('TOO_LARGE');return JSON.parse(txt);}
function safeJSON(o){return JSON.stringify(o).replace(/</g,'\\u003c');}
function cleanSource(){const d=document.documentElement.cloneNode(true);d.querySelectorAll('script[data-contract]').forEach(n=>n.remove());return '<!DOCTYPE html>\n'+d.outerHTML.replace(/function downloadHtml\(/g,'function saveHtml(').replaceAll('window.__cleanSource()', "'<!DOCTYPE html>\\n' + document.documentElement.outerHTML");}
async function reportHTML(id,env){const o=await env.BUCKET.get('report/'+id),saved=o?await o.json():null;let html=await source(id,env);
 if(saved){const state=saved.state;const key=id==='supply'?'savedState':'embState';const re=new RegExp('(<script id="'+key+'" type="application/json">)[\\s\\S]*?(<\\/script>)');html=html.replace(re,(_,a,b)=>a+safeJSON(state)+b);}
 // Session-scoped storage prevents an older device draft from replacing the authoritative online save.
 const boot='<script data-contract>window.__REPORT='+safeJSON({id,etag:o?.etag||null,updatedAt:saved?.updatedAt||null})+';window.__cleanSource='+cleanSource.toString()+';(()=>{const m=new Map();Object.defineProperty(window,"localStorage",{value:{getItem:k=>m.get(k)??null,setItem:(k,v)=>m.set(k,String(v)),removeItem:k=>m.delete(k),clear:()=>m.clear()}})})();<\/script>';
 html=html.replace(/<head([^>]*)>/i,'<head$1>'+boot);
 html=html.replaceAll("'<!DOCTYPE html>\\n' + document.documentElement.outerHTML", "window.__cleanSource()");
 html=html.replace(/(async\s+)?function saveHtml\(/,'$1function downloadHtml(');
 html=html.replace(/<\/body>/i,'<script data-contract>'+BRIDGE+'<\/script></body>');
 return html;
}
export default {async fetch(req,env){try{
 const u=new URL(req.url),p=u.pathname;
 if(req.method==='GET'&&(p==='/'||p==='/login'))return response(SHELL,200,'text/html');
 if(!env.BUCKET||!env.INITIAL_AUTH||!env.SESSION_SECRET||!env.CONTENT_KEY)return err('서비스 설정을 확인 중입니다.',503);
 if(!['GET','HEAD'].includes(req.method)&&req.headers.get('Origin')!==u.origin)return err('허용되지 않은 요청입니다.',403);
 const auth=await authRecord(env);
 if(p==='/api/login'&&req.method==='POST'){
  const ip=req.headers.get('CF-Connecting-IP')||req.headers.get('oai-authenticated-user-id')||'shared';
  const rateKey='rate/'+await sign(ip,env.SESSION_SECRET),ro=await env.BUCKET.get(rateKey),rate=ro?await ro.json():{count:0,until:0};
  if(rate.until>Date.now()&&rate.count>=8)return err('시도 횟수를 초과했습니다. 15분 후 다시 시도하세요.',429);
  const b=await json(req);if(typeof b.password!=='string'||b.password.length>256)return err('비밀번호를 확인하세요.',400);
  if(!equal(await hash(b.password,auth.salt),auth.hash)){await env.BUCKET.put(rateKey,JSON.stringify({count:rate.until>Date.now()?rate.count+1:1,until:rate.until>Date.now()?rate.until:Date.now()+900000}));return err('비밀번호가 일치하지 않습니다.',401);}
  await env.BUCKET.delete(rateKey);return response({ok:true},200,'application/json',{'Set-Cookie':await cookie(env,auth)});
 }
 if(p==='/api/logout'&&req.method==='POST')return response({ok:true},200,'application/json',{'Set-Cookie':'sm_session=; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age=0'});
 if(!await session(req,env,auth))return err('로그인 후 이용해주세요.',401);
 if(p==='/api/reports'&&req.method==='GET'){return response(await Promise.all(REPORTS.map(async r=>{const o=await env.BUCKET.get('report/'+r.id);return {...r,updatedAt:o?(await o.json()).updatedAt:null};})));}
 if(p==='/api/password'&&req.method==='POST'){
  const b=await json(req);if(typeof b.current!=='string'||typeof b.next!=='string'||b.current.length>256||b.next.length<10||b.next.length>128)return err('새 비밀번호는 10–128자로 입력하세요.',400);
  if(!equal(await hash(b.current,auth.salt),auth.hash))return err('현재 비밀번호가 일치하지 않습니다.',403);
  const salt=crypto.randomUUID(),next={salt,hash:await hash(b.next,salt),version:crypto.randomUUID().replaceAll('-','')};
  const out=await env.BUCKET.put('auth/current',JSON.stringify(next),{onlyIf:auth.etag?{etagMatches:auth.etag}:{etagDoesNotMatch:'*'}});if(!out)return err('비밀번호가 다른 곳에서 변경되었습니다. 다시 로그인하세요.',409);
  return response({ok:true},200,'application/json',{'Set-Cookie':await cookie(env,next)});
 }
 const match=p.match(/^\/(report|api\/state|api\/download)\/(offers|gap|supply)$/);
 if(match){const [,kind,id]=match;
  if(kind==='report'&&req.method==='GET')return response(await reportHTML(id,env),200,'text/html');
  if(kind==='api/download'&&req.method==='GET'){let html=await source(id,env);const o=await env.BUCKET.get('report/'+id);if(o){const s=await o.json(),key=id==='supply'?'savedState':'embState';html=html.replace(new RegExp('(<script id="'+key+'" type="application/json">)[\\s\\S]*?(<\\/script>)'),(_,a,b)=>a+safeJSON(s.state)+b);}return response(html,200,'text/html',{'Content-Disposition':'attachment; filename="SM_'+id+'.html"'});}
  if(kind==='api/state'&&req.method==='PUT'){
   const b=await json(req);if(!validState(id,b.state)||!(b.etag===null||typeof b.etag==='string'))return err('저장 데이터 형식을 확인하세요.',400);
   const updatedAt=new Date().toISOString(),value={state:b.state,updatedAt};
   const out=await env.BUCKET.put('report/'+id,JSON.stringify(value),{onlyIf:b.etag?{etagMatches:b.etag}:{etagDoesNotMatch:'*'}});
   if(!out)return err('다른 기기에서 저장한 최신본이 있습니다. 현재 내용은 HTML로 내려받아 보관한 뒤 최신본을 다시 열어주세요.',409);
   return response({etag:out.etag,updatedAt});
  }
 }
 return err('페이지를 찾을 수 없습니다.',404);
 }catch(e){console.error(e.message);return err(e.message==='TOO_LARGE'?'저장 데이터가 너무 큽니다.':'요청을 처리하지 못했습니다. 다시 시도하세요.',e instanceof SyntaxError?400:500);}}};
