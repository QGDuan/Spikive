"""Produce a readable minimal patch of the frozen LIF kernel. The historical decoder stays untouched."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=(root/'ref24/code/core.cjs').read_text()
def sub(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
sub('function required(p,cs) {','function required(p,cs,j=-1) {')
sub('pair*cs;', 'pair*cs+(j>=0?corr[j]:0);')
sub('-base/(base+gain)', '-base*(1+(j>=0?divisive[j]:0))/(base+gain)')
sub('need[j]=required(p,cs);','need[j]=required(p,cs,j);')
sub('gate.required(cached[j],cs)', 'gate.required(cached[j],cs,j)')
sub('function makePure11({read14,','function makePure11({bridge,wide,gates,sourceRow,localBias,stage,read14,')
sub('for(let k=row[id];k<row[id+1];k++){\n     const code=local[k]', '''const lastArc=row[id+1], over=bridge[id];
    for(let k=row[id];k<lastArc+(over?1:0);k++){
     const code=k===lastArc?over:local[k]''')
sub('       readout14[num14++]=j;', '''       // Context is evaluated only once. No receiver can spike before contact.
       corr[j]=0;divisive[j]=0;
       if(stage>=2){
        const src=codes[seed],dst=codes[j],start=src*K,ix=start+dst;
        const Q=wide[ix]/255, P=W[ix]/255, mm=P*(1-Q);
        const delta=Q*Q/(Q*Q+(1-Q)*(1-Q))-P*P/(P*P+(1-P)*(1-P));
        corr[j]=sourceRow[src]*(1.5*weights[1])*delta;
        if(stage>=3){
          const gain=weights[3];
          corr[j]+=gain*Math.tanh((gates[0]*Q-gates[1]*mm+localBias[dst]*(Q+mm))/gain);
          if(stage===4&&P&&gates[2]){
           let sum=0,count=0;
           for(let r=0;r<12;r++){
            const dest=codes[adj[12*j+r]];if(dest){sum+=wide[start+dest];count++}
           }
           divisive[j]=gates[2]*P*(1-sum/(255*(count||1)));
          }
        }
       }
       readout14[num14++]=j;''')
(root/'code/core26.cjs').write_text(s)
