import {readFileSync,readdirSync} from 'node:fs';
import {randomBytes,createCipheriv,pbkdf2Sync,createHash} from 'node:crypto';
import {gzipSync} from 'node:zlib';
export class Bucket {
 constructor(){this.map=new Map()}
 async get(k){const o=this.map.get(k);return o?{etag:o.etag,json:async()=>JSON.parse(o.data)}:null;}
 async put(k,data,opts={}){const old=this.map.get(k),c=opts.onlyIf;if(c?.etagMatches&&old?.etag!==c.etagMatches)return null;if(c?.etagDoesNotMatch==='*'&&old)return null;const etag=createHash('sha256').update(data).update(randomBytes(8)).digest('hex');this.map.set(k,{data,etag});return {etag};}
 async delete(k){this.map.delete(k)}
}
export async function setup(dir){
 const key=randomBytes(32),seeds={},originals={};
 for(const file of readdirSync(dir).filter(f=>f.endsWith('.html'))){const id=file.includes('오퍼')?'offers':file.includes('CFR')?'gap':'supply',iv=randomBytes(12),c=createCipheriv('aes-256-gcm',key,iv);originals[id]=readFileSync(dir+'/'+file,'utf8');const data=Buffer.concat([c.update(gzipSync(originals[id])),c.final(),c.getAuthTag()]);seeds[id]={iv:iv.toString('base64'),data:data.toString('base64')};}
 const code=readFileSync('worker/index.js','utf8').replace(/^const SEEDS=.*?;\n/,'const SEEDS='+JSON.stringify(seeds)+';\n');
 const worker=(await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'))).default;
 const password='LocalTest-SM-2026',salt='local-test',env={BUCKET:new Bucket(),CONTENT_KEY:key.toString('base64'),SESSION_SECRET:randomBytes(32).toString('hex'),INITIAL_AUTH:JSON.stringify({salt,hash:pbkdf2Sync(password,salt,100000,32,'sha256').toString('hex'),version:'testversion'})};
 return {worker,env,password,originals};
}
