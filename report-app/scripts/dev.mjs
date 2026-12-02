import http from 'node:http';
import {readFileSync} from 'node:fs';
import {setup} from '../tests/support.mjs';
const fixtures=process.env.REPORT_FIXTURES||JSON.parse(readFileSync('preview.config.json','utf8')).fixtures;
const {worker,env,password}=await setup(fixtures);
const port=Number(process.env.PORT||process.argv[process.argv.indexOf('--port')+1]||3000);
http.createServer(async(req,res)=>{try{const chunks=[];for await(const c of req)chunks.push(c);const origin='http://'+req.headers.host;const headers=new Headers();for(const [k,v]of Object.entries(req.headers))if(v)headers.set(k,Array.isArray(v)?v.join(','):v);if(headers.has('origin'))headers.set('origin',origin);if(req.url==='/__preview'){const login=await worker.fetch(new Request(origin+'/api/login',{method:'POST',headers:{Origin:origin},body:JSON.stringify({password})}),env);res.writeHead(302,{'Location':'/','Set-Cookie':login.headers.get('set-cookie')});res.end();return;}const r=await worker.fetch(new Request(origin+req.url,{method:req.method,headers,body:['GET','HEAD'].includes(req.method)?undefined:Buffer.concat(chunks)}),env);res.writeHead(r.status,Object.fromEntries(r.headers));res.end(Buffer.from(await r.arrayBuffer()));}catch(e){res.writeHead(500);res.end(e.message);}}).listen(port,'0.0.0.0',()=>console.log('Local preview on port '+port));
