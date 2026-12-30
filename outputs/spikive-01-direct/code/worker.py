from base import *
src=(O/'gsn-v0-1-release/ray/worker29.js').read_text()
def swap(old,new):
    global src
    assert src.count(old)==1,old
    src=src.replace(old,new)
swap("async function loadJoint01(p,progress){",(C/'code/direct01.js').read_text()+"\nasync function loadJoint01(p,progress){")
swap("p.mode==='joint01'&&['v0.1','v0.1-m'].includes(p.version)","((p.mode==='joint01'&&['v0.1','v0.0-wb'].includes(p.version))||(p.mode==='direct01'&&p.version==='v0.1-m'))")
swap(" check(z.W.length===4194304", """ if(p.mode==='direct01'){
   check(Object.keys(z).sort().join(',')==='bias,key,params,query,w12'&&!shared?.W&&!shared?.codes,'直连模型含有额外输入');
   return {...(shared||{}),direct01:z}
 }
 check(z.W.length===4194304""")
swap("module.exports={loadJoint01,","module.exports={makeDirect01,loadJoint01,")
swap("   net=makePure11({histogram14,n:m.n","""   if(link.direct01){
     check(q.decoder==='v0.1-m','直连模型标识不匹配');
     net=makeDirect01({n:m.n,xyz:common.xyz,adj:common.adj,...link},pack.rows.f)
   }else net=makePure11({histogram14,n:m.n""")
path=S/'worker29.js'
tmp=path.with_suffix('.tmp')
tmp.write_text(src)
tmp.replace(path)
