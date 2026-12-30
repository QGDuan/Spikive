'use strict';
const fs=require('fs'),assert=require('node:assert/strict');
// The same normalization and decoder as click15, many native seeds in one request.
let code=fs.readFileSync(__dirname+'/click15.cjs','utf8'),prefix=code.split('const before=process.cpuUsage()');
assert.equal(prefix.length,2);
new Function('require','__dirname',prefix[0]+`
const rec=[],fd=fs.openSync(dir+'/ids','w');
for(const pick of JSON.parse(fs.readFileSync(dir+'/queries.json')).rows){
 const seed=pick.seed,q=net.predict(seed),b=Buffer.from(q.ids.buffer,q.ids.byteOffset,q.ids.byteLength);
 if(seed>=0)assert.equal(q.ids[0],seed);else assert.equal(q.ids.length,0);
 fs.writeFileSync(fd,b);
 rec.push({seed,n:q.ids.length,id_sha:hash(b),waves:q.waves.length,...q.events})
}
fs.closeSync(fd);
fs.writeFileSync(dir+'/rec.json',JSON.stringify(rec));
`)(require,__dirname);
