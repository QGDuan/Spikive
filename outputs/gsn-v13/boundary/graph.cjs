'use strict'
const fs=require('node:fs'),zlib=require('node:zlib'),a=require('node:assert/strict'),crypto=require('node:crypto');
const root=process.env.V+'/ray',out=process.env.T,lib=require(root+'/decode12.js'),manifest=require(root+'/data10/manifest.json');
const read=key=>{
 const m=manifest[key],buf=Buffer.concat(m.parts.map(f=>fs.readFileSync(root+'/data10/'+f)));
 a.equal(crypto.createHash('sha256').update(buf).digest('hex'),m.sha);
 return lib.decodeArrays(m,zlib.inflateSync(buf))
}
const graphSha=Object.fromEntries(fs.readFileSync(__dirname+"/graph.sha256","utf8").trim().split("\n").map(x=>x.split(" ")));
for(const sc of 'room lounge scan24 scan97 horse garden truck bonsai'.split(' ')){
 const geometry=read(sc+'-geo'),base=read(sc+'-gs');
 a(Object.keys(geometry).every(v=>v==='adj'||v.startsWith('pick')));
 const graph=lib.prepare({adj:geometry.adj},base.order,[]);
 const check=graphSha[sc];
 const raw=Buffer.from(graph.adj.buffer,graph.adj.byteOffset,graph.adj.byteLength);
 a.equal(crypto.createHash('sha256').update(raw).digest('hex'),check);
 fs.writeFileSync(out+'/'+sc+'.adj',raw);console.log(sc,check)
}
