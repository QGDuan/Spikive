'use strict';
// Address-coded long-range inputs. They are events, never selected IDs.
// Build one inverse list per address. Lists are native population IDs.
function axons(n,K,codes,adj,W,valid,parts){
 const at=new Uint32Array(K+1),members=new Uint32Array(n),out=new Uint32Array(n);
 for(let j=0;j<n;j++)if(valid[j]&&codes[j])at[codes[j]+1]++;
 for(let d=0;d<K;d++)at[d+1]+=at[d];
 const loc=at.slice();
 for(let j=0;j<n;j++)if(valid[j]&&codes[j])members[loc[codes[j]]++]=j;
 const center=parts.includes('center'),thick=parts.includes('bundle'),sparse=parts.includes('spaced');
 const reciprocal=parts.includes('mutual'),exact=parts.includes('unit'),weak=parts.includes('soft');
 const pick=new Int32Array(K).fill(-1);
 if(center)for(let d=1;d<K;d++){
    let best=-1;
    for(let r=at[d];r<at[d+1];r++){
       const j=members[r];let v=0;
       for(let h=0;h<12;h++)v+=W[K*d+codes[adj[12*j+h]]];
       if(v>best){best=v;pick[d]=j}
    }
 }
 return function emit(seed,post,cut){
    const i=codes[seed];let m=0;
    if(!i)return out.subarray(0,0);
    for(let d=1;d<K;d++){
       let p=W[i*K+d]/255;
       if(reciprocal)p=Math.sqrt(p*W[d*K+i]/255);
       if(p<=0||p<(weak?cut:.5))continue;
       const current=Math.max(1,Math.round(4095*(exact?1:p)));
       if(center){
          const j=pick[d];if(j>=0&&j!==seed)out[m++]=(j<<12)|current;
       }else{
          const hop=sparse?Math.max(1,Math.round(Math.sqrt(at[d+1]-at[d]))):1;
          for(let r=at[d];r<at[d+1];r+=hop){
             const j=members[r];if(j!==seed)out[m++]=(j<<12)|current
          }
       }
    }
    return out.subarray(0,m);
 };
}
function configure(edit,parts){
 const direct=parts.includes('self'),mix=parts.includes('merge'),bridge=parts.some(k=>['center','bundle','spaced'].includes(k));
 let source='';
 if(parts.includes('invert')||parts.includes('flat')||parts.includes('inc')){
   const prior=parts.includes('invert')?'1-z':parts.includes('flat')?'.5':'z*z';
   edit('const {z,u:unc,cut}', 'const {z:z0,u:unc,cut}');
   source+='const z='+prior.replaceAll('z','z0')+';';
 }
 if(parts.includes('homeo')) source+='for(let d=1;d<K;d++)post[d]=pLift(post[d],bias17[codes[seed]*K+d]/32);';
 if(direct)source='for(let d=1;d<K;d++)post[d]=W[codes[seed]*K+d]/255;';
 if(mix)source='for(let d=1;d<K;d++)post[d]=(post[d]+W[codes[seed]*K+d]/255)*.5;';
 if(parts.includes('localmix'))source+='for(let d=1;d<K;d++)post[d]=(1-z)*post[d]+z*W[codes[seed]*K+d]/255;';
 if(parts.some(k=>['adaptive','down','up','reversed','evidence','adaptboth'].includes(k))){
   let scalar='z';
   if(parts.includes('down'))scalar='0';
   if(parts.includes('up'))scalar='1';
   if(parts.includes('reversed'))scalar='1-z';
   if(parts.includes('evidence'))scalar='W[idx]/255';
   if(parts.includes('adaptboth'))scalar='(z+W[idx]/255)*.5';
   source+='for(let d=1;d<K;d++){const idx=codes[seed]*K+d,b=bias17[idx]/32,w='+scalar+';post[d]=pLift(post[d],b*(b<0?1-w:w));}';
 }
 if(bridge){
   edit('const context=task({n,codes,W,K});','const emit18=arch.axons(n,K,codes,adj,W,valid,arch.parts); const context=task({n,codes,W,K});');
   source+='if(!ready[seed])compile(seed);const neighbors18=new Set();for(let h=row[seed];h<row[seed+1];h++)neighbors18.add(local[h]>>>12);const long18=emit18(seed,post,cut).filter(x=>!neighbors18.has(x>>>12));';
   edit('for(let k=row[id];k<row[id+1];k++){\n     const code=local[k],j=code>>>12,w=code&4095;',
      'const limit18=row[id+1],last18=limit18+(id===seed?long18.length:0); for(let k=row[id];k<last18;k++){\n     const code=k<limit18?local[k]:long18[k-limit18],j=code>>>12,w=code&4095;');
 }
 edit('=context(seed);gate.begin();','=context(seed);gate.begin();'+source);
}
module.exports={axons,configure};
