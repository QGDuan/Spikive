"""Build directly comparable, first-contact-only patch and evidence logger for the pair-learning experiment."""
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1];prev=root/'code'
s=(prev/'core26.cjs').read_text()
s=s.replace('base+gain>0 ? -base*(1+(j>=0?divisive[j]:0))/(base+gain)', 'base+(j>=0?amplitude[j]:gain)>0 ? -base/(base+(j>=0?amplitude[j]:gain))')
s=s.replace('if (now[j]+old[j]>=need[j]) {cross++;return 2}', '''const full=now[j]+old[j], a=branch[j];
    const enough=a===0?full>=need[j]:(a*now[j]/(1+now[j])+(1-a)*full/(1+full)>=need[j]/(1+need[j]));
    if (enough) {cross++;return 2}''')
s=s.replace('bridge,wide,gates,sourceRow,localBias,stage','bridge,wide,gates,plastic,localBias,mixing,stage')
s=s[:s.index('       corr[j]=0;')]+'''       corr[j]=gates[0];amplitude[j]=weights[3];branch[j]=0;
       if(stage>=2){
        const src=codes[seed],dst=codes[j],start=src*K,ix=start+dst;
        const Q=wide[ix]/255,P=W[ix]/255,e=Q+P*(1-Q),G=weights[3];
        // The addressed synapse modifies the amplitude of the arriving volley.
        // The receiver parameter instead acts once on first contact, independently of current.
        const drive=Q*(1-P)*gates[1]+P*(1-Q)*gates[2]+P*Q*gates[3]+e*plastic[ix];
        amplitude[j]=2*G/(1+Math.exp(-2*drive/G));
        if(stage>=3)corr[j]=e*localBias[dst];
        if(stage===4){
         let sum=0,count=0;
         for(let p=0;p<12;p++){
          const b=codes[adj[12*j+p]];
          if(b){sum+=wide[start+b];count++}
         }
         const H=P*(1-sum/(255*(count||1)));
         branch[j]=1/(1+Math.exp(-(mixing[0]+mixing[1]*H+mixing[dst+2])));
        }
       }
''' + s[s.index('       readout14[num14++]=j;'):]
assert 'divisive' not in s and 'const enough=a==='in s
(here/'joint.cjs').write_text(s)
s=(prev/'forward.cjs').read_text()
s=s[:s.index('const isolated=')]+'''const link={codes:read('codes',Uint16Array),W:read('W',Uint8Array),weights:r.w,read14:r.end,
  bridge:read('bridge',Uint32Array),stage:r.stage,gates:r.gates};
const capacity=new Float64Array(n),corr=new Float64Array(n),amplitude=new Float64Array(n),branch=new Float64Array(n);
if(r.stage>=2){
 link.wide=read('scale',Uint8Array);link.plastic=new Float64Array(2048*2048);
 const ix=read('indices',Int32Array),w=read('edge',Float64Array);assert.equal(w.length,ix.length);
 for(let j=0;j<ix.length;j++)link.plastic[ix[j]]=w[j];
 if(r.stage>=3)link.localBias=read('bias',Float64Array);
 if(r.stage===4)link.mixing=read('temporal',Float64Array)
}
''' +s[s.index('const src=fs.readFileSync'):]
s=s.replace("'corr','divisive',text)(mod,require,capacity,corr,divisive)","'corr','amplitude','branch',text)(mod,require,capacity,corr,amplitude,branch)")
s=s.replace('hi=B+G,cap=capacity[j],U=B+G*cap/(1+cap+divisive[j])','hi=B+amplitude[j],cap=capacity[j],U=B+amplitude[j]*cap/(1+cap)')
s=s.replace("const early=r.method==='F25'||!!r.stage;","const early=true;")
assert 'divisive'not in s
(here/'forward.cjs').write_text(s)
