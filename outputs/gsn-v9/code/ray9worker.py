"""Reuse the validated V8 pulse kernel. Teacher heads execute inside the same Worker."""
from ray9data import *
src=(ROOT.parent/'gsn-split/interactive/decode8.js').read_text()
code=src[:src.index(' loadRays(bytes)')]
def sub(a,b):
 global code
 assert code.count(a)==1,a
 code=code.replace(a,b)
sub(" constructor(meta,bytes,cameras,params){\n  check(bytes.length===meta.raw);this.n=meta.n;const n=this.n;"," constructor(n,arrays,cameras,params={}){\n  this.n=n;")
sub("const d=this.d=decodeArrays(meta,bytes);","const d=this.d=arrays;")
sub('this.v.push({quality,dict,stride,node,c,offset});','this.v.push({quality,dict,stride,node,c,offset,rows:h,cols:w});')
sub('  check(seed<n);','  this.gain=method===\'stable\'?this.params.stableGain:this.params.relax;\n  check(seed<n);')
sub(' splitPrompt(s,calibrated=false)', ' splitPrompt(s,calibrated=false,neutral=false)')
sub('st=d.stats,p=this.params.selector','st=d.stats,p=neutral?this.params.neutral:this.params.selector')
sub('sep=0,unobserved=1;', 'sep=0,unobserved=1,physical=1,zero=1,one=0;')
sub('unobserved=F(unobserved*','if(this.confirm){const vote=F(h.w*c);one=F(F(one*F(1-vote))+F(zero*vote));zero=F(zero*F(1-vote))}\n   if(visible===4)physical=F(physical*F(1-F(h.conf*c)));\n   unobserved=F(unobserved*')
sub('if(visible&&visible!==3&&q<.5)return false;', 'if(visible&&visible!==3&&(visible===4?F(1-physical):q)<.5)return false;')
sub("""  const h=this.hidden;
  for(let k=0;k<16;k++)h[k]=model[k];""","""  const prob=this.prob(x,model);
  if(visible===0||visible===3)return prob>=.5;
  if(F(q*prob)>=.5)return true;
  if(visible!==4||F(F(1-physical)*prob)<.5)return false;
  x[1]=q;x[6]=F(1-physical);
  let gain=this.prob(x,this.gain);
  if(this.confirm)gain=F(gain*Math.max(0,F(F(1-zero)-one)));
  return F(prob*F(q+F(gain*F(x[6]-q))))>=.5;
 }
 prob(x,model){
  const h=this.hidden;
  for(let k=0;k<16;k++)h[k]=model[k];""")
sub('return visible&&visible!==3?F(q*F(1/F(1+F(Math.exp(-score)))))>=.5:score>=0;', 'return F(1/F(1+F(Math.exp(-score))));')
sub(" predict(seed,method){"," predict(seed,method){\n  this.confirm=method==='confirm';if(this.confirm)method='stable';")
sub("const pick=['cascade',","const pick=['stable','general','relax','cascade',")
sub("const model=this.params[[","const model=this.params[method==='stable'?'general':method==='relax'?'cascade':[")
sub("this.splitPrompt(seed,method==='cascade')", "this.splitPrompt(seed,['cascade','general','relax','stable'].includes(method),method==='general'||method==='stable')")
sub("model,method==='visible'?2:", "model,method==='relax'||method==='stable'?4:method==='visible'?2:")
sub("+['cascade','observed'", "+['general','cascade','observed'")
sub("const types={'|u1':Uint8Array,","const types={'|i1':Int8Array,'<i2':Int16Array,'|u1':Uint8Array,")
(ROOT/'ray/decode9.js').write_text(code+'}\n'+(ROOT/'code/ray9loader.js').read_text())
