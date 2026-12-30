// Optional WebAssembly SIMD implementation of the receiver in w10pulse.js.
// Explicit binary64 terms mirror JavaScript's multiply-then-store to Float32Array.
typedef unsigned int U;
typedef unsigned char B;
extern double exp(double);
static inline int word(const B*b,int p){return b[p]+256*b[p+1];}
static inline int member(const B*b,int p,int k){
 return k>0?((b[p+2+((k-1)>>3)]>>(7-((k-1)&7)))&1):0;
}
static inline float ratio(float x,float y){return y>1.e-8?x/y:0;}
static inline float prob(const float*x,const float*model){
 float h[16];
 for(int k=0;k<16;k++)h[k]=model[k];
 for(int i=0;i<24;i++){
  double a=x[i];
  const float*m=model+16+16*i;
  for(int k=0;k<16;k++)h[k]=(double)h[k]+a*m[k];
 }
 float score=model[416];
 for(int k=0;k<16;k++)if(h[k]>0)score=(double)score+(double)h[k]*model[400+k];
 return 1.0f/(1.0f+(float)exp(-(double)score));
}
typedef struct {
 int dict,stride,quality,node,c;
 int code,winner,label;
 float conf,surf,w,a;
} Entry;
static const B *b;
static const float *dict,*model,*reliability;
static const Entry *view;
static const U *row;
void prepare(const B*tokens,const float*f,const float*stop,const float*gain,const Entry*p,U*out,const B*surface,int n){
 b=tokens;dict=f;model=stop;reliability=gain;view=p;row=out;
 for(int i=0;i<15;i++){
  const Entry v=p[i];
  for(int j=0;j<n;j++)out[j*15+i]=word(b,v.node+j*2)|((U)b[v.c+j]<<16)|((U)surface[n*i+j]<<24);
 }
}
int accept(int j,int S,float mx){
 float x[24];
 int J=32*j;
 float vis=0,w=0,y=0,n=0,a=0,t=0,r=0,ry=0,m=0,my=0,u=0,uy=0,ss=0,s=0,sy=0,sr=0,sry=0,sa=0,say=0,p=0,peak=0,peakY=0,sep=0,unobserved=1,physical=1,zero=1,one=0;
 for(int i=0;i<15;i++){
  const Entry *h=view+i;
  U cell=row[15*j+i];int id=cell&65535;
  float c=((cell>>16)&255)/255.f,vj=(cell>>24)/255.f;
  vis+=c;p+=vj;
  if(!c||!h->conf)continue;
  int addr=h->dict+h->stride*id,k=word(b,addr);
  int on=member(b,addr,h->winner),ok=member(b,addr,h->label),back=member(b,h->code,k);
  float l=c<h->conf?c:h->conf,wt=l*b[h->quality+h->winner]/255.f,rw=l*b[h->quality+k]/255.f;
  float aw=ratio(h->a,mx)*c,surf=h->surf<vj?h->surf:vj;
  float vote=h->w*c;
  one=one*(1-vote)+zero*vote;zero=zero*(1-vote);
  physical*=1-h->conf*c;
  unobserved*=1-h->a*c;
  w+=wt;y+=wt*on;n+=h->w;a+=aw;t+=aw*ok;r+=rw;ry+=rw*back;
  float mr=wt*rw,wa=wt*aw,ws=wt*surf,rs=rw*surf,as=aw*surf;
  m+=mr;my+=mr*on*back;sep+=mr*(1-on)*(1-back);
  u+=wa;uy+=wa*on*ok;ss+=surf;s+=ws;sy+=ws*on;
  sr+=rs;sry+=rs*back;sa+=as;say+=as*ok;
  if(as>peak){peak=as;peakY=ok;}
 }
 float q=1-unobserved;
 if(1-physical<.5f)return 0;
 float cosine=0;
 for(int k=0;k<32;k++)cosine+=dict[S+k]*dict[J+k];
 x[0]=cosine;x[1]=cosine*cosine;x[2]=ratio(y,w);x[3]=w/15;x[4]=ratio(w,vis);x[5]=vis/15;
 x[6]=w>0;x[7]=ratio(w,n);x[8]=ratio(t,a);x[9]=ratio(ry,r);x[10]=ratio(my,m);x[11]=ratio(sep,m);x[12]=ratio(uy,u);
 x[13]=a/15;x[14]=r/15;x[15]=a>0;x[16]=ratio(sy,s);x[17]=p/15;x[18]=ss/15;x[19]=s/15;
 x[20]=ratio(say,sa);x[21]=ratio(sry,sr);x[22]=peakY;x[23]=sa/15;
 float pr=prob(x,model);
 if(q*pr>=.5f)return 1;
 if((1-physical)*pr<.5f)return 0;
 x[1]=q;x[6]=1-physical;
 float gain=prob(x,reliability),sustained=1-zero-one;
 gain*=sustained>0?sustained:0;
 return pr*(q+gain*(x[6]-q))>=.5f;
}
// Top four / directed camera edges weigh 4095. Every other weight lies in
// [2048,4095], hence any two weak events inside the one-beat window suffice.
int propagate(int seed,int S,float mx,int n,int epoch,const U*starts,const U*edges,
              int*work,int*queue,int*waves){
 int *done=work,*stamp=work+n,*last=work+2*n;
 int a=0,b=1,t=0,blocked=0,count=1;
 done[seed]=epoch;queue[0]=seed;waves[2]=1;
 while(a<b&&b<n){
  int end=b;t++;
  for(;a<end&&b<n;a++){
   int i=queue[a];
   for(U k=starts[i];k<starts[i+1]&&b<n;k++){
    U code=edges[k],j=code>>12,w=code&4095;
    if(done[j]==epoch)continue;
    if(w!=4095&&(stamp[j]!=epoch||t-last[j]>1)){stamp[j]=epoch;last[j]=t;continue;}
    done[j]=epoch;
    if(accept(j,S,mx))queue[b++]=j;else blocked++;
   }
  }
  if(b>end)waves[2+count++]=b;
 }
 waves[0]=count;waves[1]=blocked;
 return b;
}
// Decode a frozen residual codebook and compute candidate prototypes in exactly
// the order of the JavaScript reference. No prototypes are shared across teachers.
void decode(int n,const U*order,const B*code,const float*books,int levels,float*f){
 for(int i=0;i<n;i++){
  float z[32]={0};float*out=f+order[i]*32;
  for(int m=0;m<levels;m++){
   const float*p=books+32*(256*m+code[m*n+i]);
   for(int k=0;k<32;k++)z[k]+=p[k];
  }
  double l=0;
  for(int k=0;k<32;k++)l+=(double)z[k]*z[k];
  l=l>0.?1./__builtin_sqrt(l):0.;
  for(int k=0;k<32;k++)out[k]=(double)z[k]*l;
 }
}
void pool(int n,const B*tokens,const float*f,const Entry*views,float*sums,float*mass,float*tmp,float*support){
 for(int v=0;v<15;v++){
  const Entry view=views[v];
  // Input preparation temporarily borrows fields of the inactive prompt.
  int rows=view.code,cols=view.winner,offset=view.label;
  for(int i=0;i<rows;i++)support[i]=0;
  for(int i=0;i<rows*32;i++)tmp[i]=0;
  for(int i=0;i<n;i++)if(tokens[view.c+i]){
   int row=word(tokens,view.node+2*i);float w=tokens[view.c+i]/255.f;
   float*p=tmp+32*row;const float*y=f+32*i;
   support[row]+=w;
   for(int k=0;k<32;k++)p[k]+=w*y[k];
  }
  for(int i=0;i<rows;i++)if(support[i]){
   int start=view.dict+i*view.stride;
   for(int u=0;u<view.stride-2;u++){
    U mask=tokens[start+2+u];
    while(mask){
     int bit=31-__builtin_clz(mask),key=u*8+8-bit;
     mask^=1U<<bit;
     if(key>=cols)continue;
     mass[offset+key]+=support[i];
     const float*y=tmp+32*i;float*x=sums+32*(offset+key);
     for(int j=0;j<32;j++)x[j]+=y[j];
    }
   }
  }
 }
}
