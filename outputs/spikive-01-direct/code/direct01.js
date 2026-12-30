// V0.1-M. No address code, lookup table, auxiliary classifier or fallback.
function makeDirect01({n,xyz,adj,direct01},f){
 const {query,key,bias,w12,params}=direct01;
 const [scale,inv,rho,gain,ticks,rank]=params;
 check(n>0&&n<1048576&&xyz.length===3*n&&adj.length===12*n&&f.length===32*n&&
       query.length===n*16&&key.length===n*16&&bias.length===3*n&&w12.length===12*n&&
       params.length===6&&params.every(Number.isFinite)&&scale>0&&inv>0&&rho>=0&&rho<=1&&gain>=0&&rank===16&&ticks===3,'直连参数不完整');
 const row=new Uint32Array(n+1),relay=new Uint32Array(12*n);
 const local=new Float32Array(12*n),ready=new Uint8Array(n);
 for(let i=0;i<=n;i++)row[i]=12*i;
 for(let k=0;k<relay.length;k++){
   if(adj[k]>=n||w12[k]>4095)throw Error('局部突触索引有误');
   relay[k]=(adj[k]<<12)|w12[k]
 }
 // Use a small cache for the feature modulation. Its contents are independent
 // of click history. All click-dependent state is reset on every call.
 function compile(i){
   if(ready[i])return;
   for(let p=row[i];p<row[i+1];p++){
     let a=0;
     const j=adj[p];
     for(let l=0;l<32;l++)a+=f[i*32+l]*f[j*32+l];
     local[p]=(relay[p]&4095)/4095*.5*(1+Math.min(1,Math.max(-1,a)))
   }
   ready[i]=1
 }
 function dot(i,j){
   let sum=0;
   for(let l=0;l<16;l++)sum+=query[i*16+l]*key[j*16+l];
   return scale*sum
 }
 function kernel14(i){
   const axes=[];
   for(let p=row[i];p<row[i+1];p++){
     const j=adj[p],dx=xyz[3*j]-xyz[3*i],dy=xyz[3*j+1]-xyz[3*i+1],dz=xyz[3*j+2]-xyz[3*i+2];
     const sq=dx*dx+dy*dy+dz*dz,len=Math.sqrt(sq)||1;
     const current=dot(i,j)+bias[3*i+2]*Math.log(sq*inv+1e-8);
     axes.push([dx/len,dy/len,dz/len,Math.max(0,Math.tanh(current))])
   }
   return axes
 }
 const state=new Uint8Array(n),u=new Float32Array(n),trace=new Float32Array(n);
 const queue=new Int32Array(n),last=new Uint8Array(n),pending=new Int32Array(n),arrive=new Float32Array(n);
 function predict(seed){
   if(!Number.isInteger(seed)||seed<0||seed>=n)throw Error('无效的高斯编号');
   const start=performance.now(),waves=[1];
   const x=xyz[3*seed],y=xyz[3*seed+1],z=xyz[3*seed+2],b=bias[3*seed],a=bias[3*seed+2];
   let end=1,begin=0,same=0,cross=0,wait=0,recycled=0,maxGap=0,events=n-1;
   state.fill(0);last.fill(0);trace.fill(0);arrive.fill(0);
   queue[0]=seed;state[seed]=1;
   for(let j=0;j<n;j++){
     if(j===seed)continue;
     const dx=xyz[3*j]-x,dy=xyz[3*j+1]-y,dz=xyz[3*j+2]-z;
     u[j]=dot(seed,j)+b+bias[j*3+1]+a*Math.log((dx*dx+dy*dy+dz*dz)*inv+1e-8);
     if(u[j]>0){queue[end++]=j;state[j]=1;same++}
   }
   const first=end-1;waves.push(end);
   const after=performance.now();
   // Two buffers per tick. Only earlier ticks can influence a new spike.
   for(let t=1;t<=ticks&&begin<end;t++){
     let count=0;
     for(let h=begin;h<end;h++){
       const i=queue[h];compile(i);
       for(let p=row[i];p<row[i+1];p++){
         const j=adj[p],w=local[p];if(state[j]||w<=0)continue;
         if(!arrive[j])pending[count++]=j;
         arrive[j]+=w;events++
       }
     }
     begin=end;
     for(let h=0;h<count;h++){
       const j=pending[h],now=arrive[j],gap=t-last[j];
       arrive[j]=0;
       if(last[j]){recycled++;maxGap=Math.max(maxGap,gap)}
       else wait++;
       const m=now+trace[j]*(gap===1?rho:rho**gap);
       trace[j]=m;last[j]=t;
       if(u[j]+gain*m/(1+m)>0){
         if(u[j]+gain*now/(1+now)>0)same++;else cross++;
         queue[end++]=j;state[j]=1;wait--
       }
     }
     if(end>begin)waves.push(end)
   }
   const stop=n-end-wait;
   return {ids:queue.slice(0,end),waves,events:{first,same,cross,wait,stop,events,touched:n-1,recycled,maxGap,decay:rho,invalid:0,terminal:0,terminalWait:0,terminalStop:0},
     blocked:stop,learned:true,seedThreshold:0,twoThreshold:0,anchorMs:after-start,propagateMs:performance.now()-after}
 }
 return {n,d:{row,relay,local:relay,kernel14,dictionary:f,direct01:true},predict,finish(){},
   stats:{mode:'direct01',kind:'direct01',rho,gain,ticks,threshold:0,low:0,edges:12*n,addedEdges:0}}
}
