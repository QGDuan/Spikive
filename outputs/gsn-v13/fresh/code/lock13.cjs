// Same core file ordering as the archived V12 independent verification.
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
const rev=process.argv[2]; if(!['12','13'].includes(rev))throw Error('revision');
const root=path.resolve(__dirname,'../../../gsn-v'+rev+'/ray');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const files={};
for(const key of ['decode12.js','boot12.js','data10/manifest.json','cache12.js'])files[key]=hash(fs.readFileSync(path.join(root,key)));
console.log(hash(JSON.stringify(files)));
