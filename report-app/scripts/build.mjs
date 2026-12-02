import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
const read=p=>readFileSync(p,'utf8');
const output='const SEEDS='+read('worker/seeds.json')+';\nconst SHELL='+JSON.stringify(read('worker/shell.html'))+';\nconst BRIDGE='+JSON.stringify(read('worker/bridge.js'))+';\n'+read('worker/server.js');
mkdirSync('dist/server',{recursive:true});mkdirSync('dist/.openai',{recursive:true});writeFileSync('worker/index.js',output);writeFileSync('dist/server/index.js',output);writeFileSync('dist/.openai/hosting.json',read('.openai/hosting.json'));
console.log('Built encrypted report app');
