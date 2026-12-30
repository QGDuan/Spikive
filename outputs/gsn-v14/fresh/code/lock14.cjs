// Same core file ordering as the archived V12 independent verification.
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
const {ray:root}=require('./paths14.cjs')(process.argv[2],process.argv[3]);
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
const files={};
for(const key of ['decode12.js','boot12.js','data10/manifest.json','cache12.js'])files[key]=hash(fs.readFileSync(path.join(root,key)));
console.log(hash(JSON.stringify(files)));
