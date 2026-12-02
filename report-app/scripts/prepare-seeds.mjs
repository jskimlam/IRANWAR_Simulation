import {readFileSync,writeFileSync,readdirSync} from 'node:fs';
import {randomBytes,createCipheriv,pbkdf2Sync} from 'node:crypto';
import {gzipSync} from 'node:zlib';
const dir=process.argv[2], key=randomBytes(32), salt=randomBytes(16).toString('hex'), password='SM-'+randomBytes(9).toString('base64url');
const seeds={};
for(const file of readdirSync(dir)) {
 const id=file.includes('오퍼')?'offers':file.includes('CFR')?'gap':'supply';
 const iv=randomBytes(12), cipher=createCipheriv('aes-256-gcm',key,iv);
 const bytes=Buffer.concat([cipher.update(gzipSync(readFileSync(dir+'/'+file))),cipher.final(),cipher.getAuthTag()]);
 seeds[id]={iv:iv.toString('base64'),data:bytes.toString('base64')};
}
writeFileSync('worker/seeds.json',JSON.stringify(seeds));
process.stdout.write(JSON.stringify({CONTENT_KEY:key.toString('base64'),SESSION_SECRET:randomBytes(32).toString('hex'),INITIAL_AUTH:JSON.stringify({salt,hash:pbkdf2Sync(password,salt,100000,32,'sha256').toString('hex'),version:randomBytes(16).toString('hex')}),password}));
