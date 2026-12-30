"""Condition the learned recovery on corroboration from two observers.
Avoid counting repeated membership bits in the same camera as new evidence.
"""
from general9 import *
import functools,subprocess
@functools.lru_cache(None)
def core():
    s=(b.j.HERE/'code/pulse6.cpp').read_text()
    for a,c in [
        ('float unobserved=1,','float physical=1,unobserved=1,no=1,one=0,np=1,op=0,'),
        ('if(c==0 || z.conf==0)continue;','''if(evidence){
          float w=z.w;
          one=one*(1-w)+no*w; no*=1-w;
          w*=c;
          op=op*(1-w)+np*w; np*=1-w;
        }
        if(c==0 || z.conf==0)continue;'''),
        ('unobserved*=1.f-z.a*c;', 'physical*=1.f-z.conf*c; unobserved*=1.f-z.a*c;'),
        ('evidence[2]=(2*t-a)*maxA;', 'evidence[2]=(2*t-a)*maxA; evidence[3]=1-physical; evidence[4]=std::max(0.f,1.f-no-one); evidence[5]=std::max(0.f,1.f-np-op);'),
        ('float x[D],info[3];','float x[D],info[6];'),
        ('if(mode==7)value=', '''if(mode==12||mode==13){
         value=p*info[0]-.5f;
         if(value<0 && p*info[3]>=.5f){
            x[1]=info[0]; x[6]=info[3];
            float r=1.f/(1.f+std::exp(-model[1].infer(x)));
            r*=info[mode-8];
            value=p*(info[0]+r*(info[3]-info[0]))-.5f;
         }
       }
       if(mode==7)value=''')]:
        if s.count(a)!=1:raise RuntimeError(a)
        s=s.replace(a,c)
    with tempfile.TemporaryDirectory()as td:
        p=Path(td)
        (p/'core.cpp').write_text(s)
        subprocess.run(['g++','-O3','-std=c++17','-march=native','-fno-strict-aliasing','-fopenmp','-fPIC','-shared',str(p/'core.cpp'),'-o',str(p/'core.so')],check=True)
        lib=ct.CDLL(str(p/'core.so'))
        for name in ('open6','close6','infer6','probes6'):
            f,g=getattr(lib,name),getattr(b.j.native(),name)
            f.argtypes=g.argtypes;f.restype=g.restype
        return lib
def bind(z):
    lib=core()
    z.lib.close6(z.ptr);z.lib=lib
    z.ptr=lib.open6(z.p.remote.ctypes.data,z.p.buf,z.p.model.ctypes.data,z.surface.ctypes.data,z.f.f.ctypes.data,z.threads)
