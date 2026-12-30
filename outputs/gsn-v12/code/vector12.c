// Same rounding as the scalar decoder. No trained parameters are compiled here.
typedef unsigned int u32;
typedef unsigned char u8;
void expand(int n,const u32 *order,const u8 *codes,const float *books,int levels,float *out){
  for(int i=0;i<n;i++){
    float z[32]={0};
    for(int m=0;m<levels;m++){
      const float *v=books+32*(m*256+codes[m*n+i]);
      for(int k=0;k<32;k++)z[k]+=v[k];
    }
    double l=0;
    for(int k=0;k<32;k++)l+=(double)z[k]*z[k];
    const double inv=l?1./__builtin_sqrt(l):0;
    float *f=out+32*order[i];
    for(int k=0;k<32;k++)f[k]=(double)z[k]*inv;
  }
}
