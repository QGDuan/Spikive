'use strict';
// Materialize the actual browser 2DGS, including RGB SH and the current teacher's
// 32 reconstructed features. Column order follows the full precision FHGS PLY.
function modelBlob11(m,f,scene,teacher,meta,head){
 const radio=teacher==='radio'; if(radio&&(!head||head.byteLength!==264836))throw Error("缺少选区特征读出权重");
 const {xyz,tangent,opacity,sh}=m,n=xyz.length/3;
 if(!sh||f.length!==n*32||meta.n!==n)throw Error('点数与特征不匹配');
 const fields=(name,count)=>Array.from({length:count},(_,i)=>name+'_'+i);
 const keys=['x','y','z','nx','ny','nz',...fields('f_dc',3),...fields('f_rest',45),'opacity',...fields('scale',2),...fields('rot',4),...fields('semantic',32)];
 const parts=[['ply','format binary_little_endian 1.0','comment FHGS GSN web reconstruction '+scene+' '+teacher,
   'comment Backbone '+meta.backbone,'comment Source SHA256 '+(meta.plySha||'pending'),'comment Compressed browser geometry and unit-normalized feature reconstruction',
   radio?'comment GSN11 MLP 33 128 1536 '+meta.mlpSha:'comment GSN own instance features 32',
   'element vertex '+n,...keys.map(k=>'property float '+k),...(radio?['element gsn_readout 264836','property uchar data']:[]),'end_header',''].join('\n')];
 const {dc,codes,books,levels}=sh;
 const batch=8192;
 for(let start=0;start<n;start+=batch){
  const end=Math.min(n,start+batch),buf=new Float32Array((end-start)*keys.length);
  for(let i=start;i<end;i++){
   const k=i*6,j=3*i,b=(i-start)*keys.length;
   for(let a=0;a<3;a++){
    buf[b+a]=xyz[j+a];buf[b+6+a]=(dc[j+a]-.5)/.28209479177387814
   }
   for(let l=0;l<levels;l++){
    const u=codes?45*(l*256+codes[levels*i+l]):45*i;
    for(let q=0;q<45;q++)buf[b+9+q]+=books[u+q]
   }
   const p=Math.max(.0000001,Math.min(.9999999,opacity[i]/255));
   buf[b+54]=Math.log(p/(1-p));
   const a=Math.hypot(tangent[k],tangent[k+1],tangent[k+2])||1e-12;
   const d=Math.hypot(tangent[k+3],tangent[k+4],tangent[k+5])||1e-12;
   buf[b+55]=Math.log(a);buf[b+56]=Math.log(d);
   const ax=tangent[k]/a,ay=tangent[k+1]/a,az=tangent[k+2]/a;
   const bx=tangent[k+3]/d,by=tangent[k+4]/d,bz=tangent[k+5]/d;
   const cx=ay*bz-az*by,cy=az*bx-ax*bz,cz=ax*by-ay*bx;
   const tr=ax+by+cz;
   let w,x,y,z;
   if(tr>0){const s=2*Math.sqrt(1+tr);w=s/4;x=(bz-cy)/s;y=(cx-az)/s;z=(ay-bx)/s}
   else if(ax>by&&ax>cz){const s=2*Math.sqrt(1+ax-by-cz);w=(bz-cy)/s;x=s/4;y=(bx+ay)/s;z=(cx+az)/s}
   else if(by>cz){const s=2*Math.sqrt(1+by-ax-cz);w=(cx-az)/s;x=(bx+ay)/s;y=s/4;z=(cy+bz)/s}
   else{const s=2*Math.sqrt(1+cz-ax-by);w=(ay-bx)/s;x=(cx+az)/s;y=(cy+bz)/s;z=s/4}
   buf[b+57]=w;buf[b+58]=x;buf[b+59]=y;buf[b+60]=z;
   for(let k=0;k<32;k++)buf[b+61+k]=f[32*i+k]
  }
  parts.push(new Blob([buf]))
 }
 if(radio)parts.push(head);return new Blob(parts,{type:'application/octet-stream'})
}

if(typeof module!=='undefined')module.exports={modelBlob11};
