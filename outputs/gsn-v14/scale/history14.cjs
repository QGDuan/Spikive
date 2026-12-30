/** Replay the two archived JS defaults directly on their verified packed data.
 * Input carries only historical pixel coordinates, no masks and no target labels.
 */
const fs=require('fs'),zlib=require('zlib'),crypto=require('crypto'),vm=require('vm');
const sc=process.argv[2], args=JSON.parse(fs.readFileSync(0,'utf8'));
const b=fs.readFileSync('../../gsn-web/scenes/'+sc+'.gsn');
const sha=crypto.createHash('sha256').update(b).digest('hex');
const hdr=b.readUInt32LE(4), data=zlib.inflateSync(b.subarray(8+hdr));
const meta=JSON.parse(b.subarray(8,8+hdr));
const cls={int32:Int32Array,uint8:Uint8Array,float32:Float32Array};
for(const [k,[t,start,n]] of Object.entries(meta.arrays))
  meta[k]=new cls[t](data.buffer,data.byteOffset+start,n);
const dec=['gsn-web/full','gsn-lab/offline'].map(d=>{
 const src=['catalog','engine'].map(k=>fs.readFileSync('../../'+d+'/'+k+'.js','utf8')).join('\n');
 const {catalog,Neurons}=vm.runInNewContext(src+'\n;({catalog,Neurons})',{performance,isContext:()=>false});
 if(catalog[sc].sha!==sha)throw Error('packet mismatch');
 return new Neurons(meta);
});
for(const [view,x,y] of args){
 const i=meta.views.findIndex(v=>Number(v.id)===view);
 if(i<0)throw Error('unknown view');
 const j=meta['pick'+i][y*meta.views[i].w+x];
 const get=d=>j<0?null:(sc==='scan97'?d.query(j,'bank',1):null)||d.query(j,'gsn');
 const [a,c]=dec.map(get);
 if(a?.mode!==c?.mode||a?.ids.length!==c?.ids.length||a?.ids.some((v,k)=>v!==c.ids[k]))
   throw Error('morning and noon diverge');
 const ids=a?Buffer.from(a.ids.buffer,a.ids.byteOffset,a.ids.byteLength):Buffer.alloc(0);
 const prefix=Buffer.alloc(12);prefix.writeInt32LE(j);prefix.writeInt32LE(ids.length/4,4);prefix.writeInt32LE(a?.mode==='bank'?1:0,8);
 process.stdout.write(prefix);process.stdout.write(ids);
}
