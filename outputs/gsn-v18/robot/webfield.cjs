'use strict';
// Construct the same native W14 network used for interactive clicks.
// Only the current 3D feature codebooks and indices are decoded, including for RADIO.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),
      zlib=require('node:zlib'),crypto=require('node:crypto');
const root=path.resolve(__dirname,'../ray');
const lib=require(root+'/decode12.js');
const sha=x=>crypto.createHash('sha256').update(x).digest('hex');
const boot=JSON.parse(fs.readFileSync(root+'/boot12.js','utf8').trim().slice(12,-1));
const {catalog,packs,classes}=boot;
const frozen=JSON.parse(fs.readFileSync(root+'/decode12.js','utf8').match(/const frozen14=(.*);/)[1]);
const local=x=>path.join(__dirname,x);
const load=x=>JSON.parse(fs.readFileSync(local(x),'utf8'));
function save(x,item){
 const f=local(x);fs.mkdirSync(path.dirname(f),{recursive:true});
 fs.writeFileSync(f+'.part',JSON.stringify(item));fs.renameSync(f+'.part',f);
}
function unpack(key,only){
 const m=packs[key];
 assert.equal(m.kind,'deflate');assert(m.parts.every(q=>/^[a-z0-9-]+\.bin$/.test(q)));
 const packed=Buffer.concat(m.parts.map(f=>fs.readFileSync(root+'/data10/'+f)));
 assert.equal(packed.length,m.packed);assert.equal(sha(packed),m.sha);
 const raw=new Uint8Array(zlib.inflateSync(packed));
 const meta=only?{...m,map:Object.fromEntries(only.map(k=>[k,m.map[k]]))}:m;
 return lib.decodeArrays(meta,raw);
}
function context(scene){
 const g=unpack(scene+'-gs');
 const graph=lib.prepare(unpack(scene+'-geo'),g.order,catalog[scene]);
 return {scene,g,graph};
}
function field({scene,g,graph},teacher){
 const key=scene+'-'+teacher,sy=key+'-syn',patch=key+'-pose',m=packs[key],s=packs[sy],d=frozen[key];
 assert.equal(m.featureSha,s.featureSha);assert.equal(m.n,s.n);
 for(const id of [key,sy,patch])assert.equal(packs[id].teacher,teacher);
 const pose=unpack(patch),picks=lib.posePicks(graph,pose),model=lib.poseModel(g,pose);
 const field=unpack(key,['books','codes']);
 assert.deepEqual(Object.keys(field).sort(),['books','codes']);
 const f=lib.vector12(field,m.n,g.order).f;
 assert.equal(sha(f),sha(lib.features(field,m.n,g.order)));
 const link=lib.unpackSynapse12(unpack(sy),m.n,g.order,s);
 assert.equal(sha(link.codes),s.sourceIx);
 const matched=d?.field===m.sha&&d.appearance===packs[scene+'-gs'].sha&&d.adjacency===packs[scene+'-geo'].sha;
 const net=lib.makePure11({n:m.n,xyz:model.xyz,adj:graph.adj,topology:graph.topology,
              histogram14:matched?d.values:null,...link},f,'learned-'+s.style);
 return {f,net,picks,n:m.n,model}
}
module.exports={context,field,boot,sha,lib};
