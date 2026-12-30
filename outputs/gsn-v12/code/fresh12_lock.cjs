// Release identity. Compute at freeze, before running any V12 fresh queries.
const crypto=require('node:crypto'),fs=require('node:fs'),path=require('node:path');
const hash=x=>crypto.createHash('sha256').update(x).digest('hex'),files={};
for(const key of ['decode12.js','boot12.js','data10/manifest.json','cache12.js']){
  files[key]=hash(fs.readFileSync(path.join(__dirname,'../ray',key)));
}
console.log(hash(JSON.stringify(files)));
