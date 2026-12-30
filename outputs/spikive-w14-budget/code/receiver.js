// Source reads its 13 physical keys. Each reached receiver compares query
// evidence with the zero response via the same scalar voltage threshold.
function receiver14(w,f,adj){
 if(w.length!==48||!w.every(Number.isFinite))throw Error('接收参数无效');
 const diff=new Float64Array(32),weights=new Float64Array(13);
 const hasMLP=w.slice(40).some(v=>v!==0);
 const context=hasMLP&&w.slice(8,40).some((v,i)=>i%4===2&&v!==0);
 function read(i){
    if(!context)return;
    diff.fill(0);let den=0;
    for(let r=0;r<13;r++){
       const j=r?adj[12*i+r-1]:i;
       let dot=0;
       for(let l=0;l<32;l++)dot+=f[i*32+l]*f[j*32+l];
       const z=Math.exp(dot);
       weights[r]=z;den+=z;
       for(let l=0;l<32;l++)diff[l]+=z*f[j*32+l]
    }
    for(let k=0;k<32;k++)diff[k]=diff[k]/den-f[i*32+k];
    for(let r=0;r<13;r++)weights[r]/=den
 }
 function feedback(j,x,cs){
    if(!hasMLP)return 0;
    let d=0,u=0;
    if(context)for(let k=0;k<32;k++)d+=diff[k]*f[j*32+k];
    for(let l=0;l<8;l++){
       const k=8+4*l;
       u+=w[40+l]*Math.tanh(w[k]*x+w[k+1]*cs+w[k+2]*d+w[k+3])
    }
    return u
 }
 function conductance(s,h){
    const e=s*h;
    const z=w[5]+w[6]*(2*s-1)+w[7]*(2*h-1);
    return e/(e+(1-e)*Math.exp(-z))
 }
 return {read,feedback,conductance,weights,context}
}
