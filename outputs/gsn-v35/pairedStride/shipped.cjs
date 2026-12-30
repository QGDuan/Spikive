'use strict';
// Byte-for-byte local replay. Only seed rows and the frozen W14 packages reach this process.
const path=require('node:path'),fs=require('node:fs'),z=require('node:zlib'),A=require('node:assert/strict');
const sha=x=>require('node:crypto').createHash('sha256').update(x).digest('hex');
const ray=path.resolve(__dirname,'../../gsn-v34/ray');
const [mode,scene]=process.argv.slice(2);
const seeds=JSON.parse(fs.readFileSync(0));
const worker=require(ray+'/worker29.js'),predict=require(ray+'/multi29.js').predictMany29;
const text=k=>fs.readFileSync(ray+'/'+k,'utf8');
const parse=k=>JSON.parse(text(k).split('\n')[0].split('=').slice(1).join('=').trim().replace(/;$/,''));
function payload(m,folder=''){
 const b=Buffer.concat(m.parts.map(k=>fs.readFileSync(path.join(ray,folder,k))));
 A.equal(sha(b),m.sha);A.equal(b.length,m.packed);
 const raw=new Uint8Array(z.inflateSync(b));A.equal(raw.length,m.raw);return raw;
}
function original(s){
 const boot=parse('boot12.js'),graphs=parse('graph18.js'),frozen=JSON.parse(text('worker29.js').match(/const frozen14=(.*);/)[1]);
 const key=s+'-sam2',n=boot.packs[key].n,syn=boot.packs[key+'-syn'],g=graphs[key];
 const unpack=name=>worker.decodeArrays(boot.packs[name],payload(boot.packs[name],'data10'));
 const shared=unpack(s+'-gs'),geom=worker.prepare(unpack(s+'-geo'),shared.order,boot.catalog[s]);
 const xyz=worker.poseModel(shared,unpack(key+'-pose')).xyz;
 const info=worker.unpackSynapse12(unpack(key+'-syn'),n,shared.order,syn);
 const f=worker.vector12(unpack(key),n,shared.order).f;
 const net=worker.makePure11({n,xyz,adj:geom.adj,topology:geom.topology,...info,histogram14:frozen[key].values},f,'learned-'+syn.style);
 A.ok(net.hydrate18(payload(g)));A.equal(sha(net.d.local),g.graph);return net;
}
function active(tag){
 const m=parse('boot33.js').w14[tag],n=m.n;
 const {xyz,adj,codes,W,temporal,end14,books,fc}=worker.decodeArrays(m,payload(m,'w14d'));
 const f=worker.vector12({books,codes:fc},n,Uint32Array.from({length:n},(_,i)=>i)).f;
 A.equal(sha(f),m.fSha);A.equal(sha(xyz),m.xyzSha);
 const net=worker.makePure11({n,xyz,adj,codes,W,weights:Array.from(temporal),read14:Array.from(end14)},f,'learned-odds');
 A.ok(net.hydrate18(payload(m.edges,'w14d')));A.equal(sha(net.d.local),m.graphSha);return net;
}
const net=(mode==='core'?original:active)(scene);
const out={scene,mode,n:net.n,worker:sha(text('worker29.js')),graph:sha(net.d.local),events:[]};
for(const [q,seed] of seeds){
 if(seed<0){out.events.push({q,seed});continue}
 const r=predict(net,[{id:seed,label:1}]),ids=Uint32Array.from(r.ids);
 A.equal(ids[0],seed);A.equal(ids.length,r.waves.at(-1));
 const x=Buffer.alloc(Math.ceil(net.n/8));
 for(const i of ids){A.ok(i>=0&&i<net.n);A.equal(x[i>>>3]&(128>>(i&7)),0);x[i>>>3]|=128>>(i&7)}
 out.events.push({q,seed,entries:ids.length,ids:sha(ids),members:sha(x),bits:x.toString('base64')});
}
process.stdout.write(JSON.stringify(out));
