"""Patch only W14's receiver potential and version-scoped weight loader."""
from base import *
src=(A/'worker29.js').read_text()
def sub(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a))
 src=src.replace(a,b)
sub('function required(p,cs) {','function required(p,cs,delta=0) {')
sub('const base = bias + prior*(2*p-1) + pair*cs;','const base = bias + prior*(2*p-1) + pair*cs + delta;')
sub('function push(j,t,p,cs,ce,sh) {','function push(j,t,p,cs,ce,sh,delta=0) {')
sub('need[j]=required(p,cs);','need[j]=required(p,cs,delta);')
sub('function makePure11({read14,histogram14,','function makePure11({read14,beta01=null,histogram14,')
sub(' const memory14=new Float32Array(n);',""" if(beta01!==null)check(beta01.length===96&&beta01.every(Number.isFinite),'接收端权重异常');
 const memory14=new Float32Array(n);""")
sub('     let cs=0;\n     if(stamp[j]!==epoch){','     let cs=0,adjust01=0;\n     if(stamp[j]!==epoch){')
sub('       if(!memory14[j]){',"""       // Mean squared distance from seed to the field minus squared distance to j.
       // Only paid once per reached neuron. Keep the W14 terminal readout intact.
       if(beta01)for(let k=0;k<32;k++){
         const r=f[j*32+k];
         adjust01+=beta01[k]*(beta01[64+k]-r*r+2*f[seed*32+k]*(r-beta01[32+k]))
       }
       if(!memory14[j]){""")
sub('gate.first(j)&&gate.required(cached[j],cs)<0?0:dot(id,j),w/4095);','gate.first(j)&&gate.required(cached[j],cs,adjust01)<0?0:dot(id,j),w/4095,adjust01);')
sub("if(typeof module!=='undefined'&&module.exports)module.exports={decodeArrays,",r"""async function loadJoint01(p,progress){
 check(p.mode==='joint01'&&['v0.1','v0.1-m'].includes(p.version)&&p.graphSha===p.sha&&p.n>0,'权重来源无效');
 async function packet(d){
   check(/^[a-f0-9]{64}$/.test(d.sha)&&d.parts.length>0&&d.parts.every((x,i)=>x===p.scene+'-'+d.sha.slice(0,20)+'-'+i+'.bin'&&/^[a-zA-Z0-9_-]+\.bin$/.test(x)),'权重索引有误');
   return decodeArrays(d,new Uint8Array(await W10read(d,'joint01/','auto',progress)))
 }
 const [z,shared]=await Promise.all([packet({...p,packed:p.packedNet||p.packed}),p.shared?packet(p.shared):null]);
 check(z.W.length===4194304&&z.codes.length===p.n&&z.temporal.length===5&&z.end14.length===4&&z.beta01.length===96,'联合权重尺寸有误');
 return {...(shared||{}),codes:z.codes,W:z.W,weights:Array.from(z.temporal),read14:Array.from(z.end14),beta01:z.beta01}
}
if(typeof module!=='undefined'&&module.exports)module.exports={loadJoint01,decodeArrays,""")
sub("  const key=tag+'@'+m.sha+'/'+s.sha+'/'", """  const joint=q.joint;
  check(joint?teacher==='sam2'&&!q.file&&!joint.shared&&joint.version===q.decoder&&joint.scene===scene&&joint.n===m.n:(!q.decoder||q.decoder==='v0.0'),'选择的网络与场景不一致');
  const synSha=joint?joint.sha:s.sha;
  const key=tag+'@'+m.sha+'/'+synSha+'/'""")
sub("const ok18=!useFile","const ok18=!joint&&!useFile")
sub("manifest[pose].packed+s.packed+","manifest[pose].packed+(joint||s).packed+")
sub("const synapseTask=cached?null:Promise.all([baseTask,load(syn,'auto')])","""const synapseTask=cached?null:joint?loadJoint01(joint,size=>{progress+=size;post({type:'progress',done:progress,total})}):Promise.all([baseTask,load(syn,'auto')])""")
sub('synapseSha:s.sha','synapseSha:synSha')
sub("   net=makePure11({histogram14,", """   if(joint){
     const digest=async v=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',v)),x=>x.toString(16).padStart(2,'0')).join('');
     check(await digest(pack.rows.f)===joint.featureSha,'冻结特征与权重不匹配')
   }
   net=makePure11({histogram14,""")
out=S/'worker29.js'
tmp=out.with_suffix('.pending');tmp.write_text(src);tmp.replace(out)
print(hs(out))
