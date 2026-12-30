// Reconstitute actual historical network inputs from shipped bytes, not from evaluation artifacts.
const fs=require('fs'),P=require('path'),z=require('zlib'),A=require('assert/strict'),sha=x=>require('crypto').createHash('sha256').update(x).digest('hex');
const O=P.resolve(__dirname,'../..'),root=O+'/gsn-v33/ray',base=O+'/gsn-v14/ray',lib=require(root+'/worker29.js'),v=require(base+'/decode12.js');
const boot=JSON.parse(fs.readFileSync(base+'/boot12.js','utf8').trim().slice(12,-1)),db=JSON.parse(fs.readFileSync(root+'/boot33.js','utf8').split('\n')[0].slice(13,-1));
function raw(m,dir){const x=Buffer.concat(m.parts.map(k=>fs.readFileSync(dir+'/'+k)));A.equal(sha(x),m.sha);return new Uint8Array(z.inflateSync(x))}
const save=(s,fields)=>{
 const dest=process.env.T+'/fit/'+s;fs.mkdirSync(dest,{recursive:true});const info={};
 for(const [k,x]of Object.entries(fields)){fs.writeFileSync(dest+'/'+k,x);info[k]=sha(x)}
 fs.writeFileSync(dest+'/proof.json',JSON.stringify(info))};
for(const s of Object.keys(boot.catalog)){
 const parse=k=>v.decodeArrays(boot.packs[k],raw(boot.packs[k],base+'/data10'));
 const shared=parse(s+'-gs'),g=v.prepare(parse(s+'-geo'),shared.order,boot.catalog[s]);
 const k=s+'-sam2-syn',meta=boot.packs[k],link=v.unpackSynapse12(parse(k),meta.n,shared.order,meta);
 save(s,{adj:g.adj,codes:link.codes,W:link.W})
}
for(const [s,m]of Object.entries(db.w14)){
 const x=lib.decodeArrays(m,raw(m,root+'/w14d'));
 const {xyz,adj,codes,W}=x;const f=x.f||lib.vector12({books:x.books,codes:x.fc},m.n,Uint32Array.from({length:m.n},(_,i)=>i)).f;
 A.equal(sha(f),m.fSha);save(s,{xyz,adj,codes,W,f})
}
