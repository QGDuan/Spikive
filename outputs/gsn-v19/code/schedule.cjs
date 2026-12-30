'use strict';
// The epoch (prompt) and tick (frontier) are distinct. Receive the entire
// frontier before testing whether its mass alone suffices for firing.
function patch(src,parts,keepContacts){
 function change(a,b){
   if(src.split(a).length!==2) throw Error('Missing ABI: '+a);
   src=src.replace(a,b)
 }
 if(keepContacts){
    change("return {n,d:{row,relay:local","return {contact(seed){const x=new Uint8Array(Math.ceil(n/8)); function set(i){x[i>>>3]|=128>>>(i&7)}if(seed>=0){set(seed); for(let j=0;j<num14;j++)set(readout14[j])}return x},n,d:{row,relay:local");
 }
 if(parts.includes('sync')){
   change('function stats() {',`function flush(j){
      if(now[j]>=need[j]) {same++;return 1}
      if(now[j]+old[j]>=need[j]) {cross++;return 2}
      return 0
   }
   function stats() {`);
   change('return {begin,first,push,score,required,stats,','return {begin,first,push,score,required,stats,flush,');
   change('const stamp = new Uint32Array(n), last = new Uint32Array(n);',
        'const stamp = new Uint32Array(n), last = new Uint32Array(n);');
   const a=`    if (now[j]>=need[j]) {same++;return 1}
    if (now[j]+old[j]>=need[j]) {cross++;return 2}
    return 0;`;
   change(a,'    return 0;');
   change('const coreEpoch14=new Uint32Array(n),','const inbox=new Uint32Array(n),pending=new Uint8Array(n),coreEpoch14=new Uint32Array(n),');
   change('const end=b;t++;','const end=b;t++;let arrivals=0;');
   change('if(!state)continue;','if(!state){if(!pending[j]){pending[j]=1;inbox[arrivals++]=j}continue;}');
   change('if(b>end)waves.push(b)',`for(let h=0;h<arrivals;h++){
       const j=inbox[h];pending[j]=0;
       if(gate.flush(j)){coreEpoch14[j]=epoch;done[j]=epoch;queue[b++]=j}
   }
   if(b>end)waves.push(b)`)
 }
 if(parts.includes('unique')){
   // The distal successor may already be on the local list. Keep at most
   // one current from each sender to a receiver. Local reverse arcs count.
   change('const code=local[k],j=code>>>12,w=code&4095;', 'const code=local[k],j=code>>>12,w=code&4095;');
   change('if(!w||done[j]===epoch)continue;',`if(!w||done[j]===epoch)continue;
      if(k===row[id+1]-1&&far&&codes[id]){
         let duplicate=false;
         for(let j0=row[id];j0<k;j0++)if((local[j0]>>>12)===j&&(local[j0]&4095)){duplicate=true;break}
         if(duplicate)continue;
      }`)
 }
 return src
}
module.exports={patch}
