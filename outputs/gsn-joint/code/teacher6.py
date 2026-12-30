"""Read immutable V5 training camera tokens. No evaluation masks or clicks."""
from pathlib import Path
import numpy as np
import json,hashlib,struct,zipfile,zlib
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'gsn-online'
SURFACE=Path('/dev/shm/gsn6/surface')
def sha(x):return hashlib.sha256(x).hexdigest()
class Teacher6:
    def __init__(self,scene,arm='relief',path=None):
        self.scene=scene;self.arm=arm
        self.path=Path(path) if path else BASE/'checkpoints'/arm/f'{scene}.zip'
        with zipfile.ZipFile(self.path)as z:
            self.success=a=json.loads(z.read('success.json'))
            base='samples/'+str(a['checkpoints'][-1])+'/'
            checks=json.loads(z.read('sha256.json'))
            def take(name):
                data=z.read(name)
                if sha(data)!=checks[name]:raise ValueError('record checksum '+name)
                return data
            self.cfg=json.loads(take('config.json'))
            self.meta=m=json.loads(take(base+'meta.json'))
            self.done=b=json.loads(take(base+'DONE'))
            raw=take(base+'tokens.bin')
            assert sha(raw)==b['token_sha256'] and a['model_sha256']==b['model_sha256']
            assert sha(z.read('success.json'))==checks['success.json']
        self.views=m['token_views']
        assert not set(self.views)&set(m['eval_views'])
        assert set(self.views)<=set(m['train'])
        assert self.views==a['online']['views'] and len(set(self.views))==15
        assert m['name']==scene and m['version']==arm and m['feature_sha256']==b['feature_sha256']
        buf=zlib.decompress(raw)
        n,k=struct.unpack_from('<II',buf);self.n=n
        assert k==len(self.views)==15 and n==a['n']==m['n']==b['n']
        o=8;self.tokens=[];self.conf=np.empty((k,n),'u1');self.win=np.empty((k,n),'u2')
        self.q=np.empty((k,n),'u1')
        for i in range(k):
            h,w,l=struct.unpack_from('<III',buf,o);o+=12
            assert l==(w+6)//8
            q=np.frombuffer(buf,'u1',w,o);o+=w
            winners=np.ndarray((h,),'<u2',buf,o,(l+2,))
            bits=np.ndarray((h,l),'u1',buf,o+2,(l+2,1));o+=h*(l+2)
            idx=np.frombuffer(buf,'<u2',n,o);o+=2*n
            self.conf[i]=np.frombuffer(buf,'u1',n,o);o+=n
            assert int(idx.max())<h and int(winners.max())<w and q[0]==0
            self.win[i]=winners[idx]
            self.q[i]=q[self.win[i]]
            self.tokens.append((idx,bits,q))
        assert o==len(buf)

    def load_surface(self,folder=None):
        """Attach unquantized evidence only after confirming camera order and geometry."""
        if folder is None:
            folder=SURFACE if self.arm=='relief' else SURFACE.parent/f'surface_{self.arm}'
        tag='' if self.arm=='relief'else self.arm+'_'
        if Path(folder).name in ('surface_calibrated','surface_consensus'):
            tag+=Path(folder).name.removeprefix('surface_')+'_'
        proof=json.loads((ROOT/'logs'/f'teacher6_{tag}{self.scene}.json').read_text())
        if proof['views']!=self.views or proof['excluded']!=self.meta['eval_views']:
            raise ValueError('wrong camera provenance')
        for k in ['feature_sha256','model_sha256','token_sha256']:
            if proof[k]!=self.done[k]:raise ValueError('mismatched surface and graph')
        path=Path(folder)/f'{self.scene}.npz'
        if sha(path.read_bytes())!=proof['surface_sha256']:raise ValueError('wrong surface file')
        with np.load(path,allow_pickle=False)as z:
            if z['views'].tolist()!=self.views:raise ValueError('camera order')
            self.mass,self.peak,self.photo=(z[k]for k in ('sum','max','quality'))
        for x in (self.mass,self.peak,self.photo):
            if x.shape!=self.win.shape or x.dtype!='f4' or not np.isfinite(x).all() or x.min()<0:
                raise ValueError('surface shape, type or range')
            x.flags.writeable=False
        if not (self.mass>=self.peak).all() or self.photo.max()>1 or self.peak.max()>1:
            raise ValueError('bad visibility measurement')
        return self

    def _range(self,fold):
        if fold is None:return range(len(self.views))
        if fold not in (0,1):raise ValueError('expected alternating fold 0 or 1')
        return range(int(fold),len(self.views),2)

    def _ids(self,v):
        a=np.asarray(v)
        if a.ndim>1 or a.dtype.kind not in 'iu' or (a.size and (a.min()<0 or a.max()>=self.n)):
            raise ValueError('need a scalar or flat array of valid Gaussian IDs')
        return a.astype('i4',copy=False)

    def node(self,ids=None,fold=None):
        """Surface is integrated visible area in stride-2 sample units, across selected views."""
        if not hasattr(self,'mass'):self.load_surface()
        ix=self._ids(ids) if ids is not None else slice(None)
        views=self._range(fold)
        a=self.mass[views][:,ix].astype('f8')
        m=a.sum(0);q=(a*self.photo[views][:,ix]).sum(0)
        return dict(surface=m,peak=self.peak[views][:,ix].max(0),quality=q/np.maximum(m,1e-30),
                    visible=(a>0).sum(0),n_eff=m*m/np.maximum((a*a).sum(0),1e-30))

    def pair(self,src,dst,fold=None):
        """Paired flat arrays or a seed and flat candidates. Each camera supplies one vote.
        yes/weight is the original directed integer vote. same/split (in surface
        sample units) are symmetric and use *both* prompts, not winner-ID equality.
        A zero denominator is unknown, never interpreted as a negative label.
        Call repeatedly with bounded chunks for very large graphs.
        """
        if not hasattr(self,'mass'):self.load_surface()
        u,v=np.broadcast_arrays(self._ids(src),self._ids(dst))
        d={k:np.zeros(u.shape,'u4' if k in ('yes','weight','reverse_yes','reverse_weight') else 'f8')
           for k in ('yes','weight','reverse_yes','reverse_weight','co','same','split','sq')}
        for i in self._range(fold):
            loc,bits,_=self.tokens[i]
            vis=np.minimum(self.conf[i,u],self.conf[i,v]).astype('u4')
            def vote(a,b):
                key=self.win[i,a].astype('i4')-1
                j=np.maximum(0,key)
                y=(bits[loc[b],j>>3]>>(7-(j&7)))&1
                w=vis*self.q[i,a].astype('u4')
                # No teacher label at zero confidence or absent prompt.
                return w*y.astype('u4'),w
            yes,w=vote(u,v);rev,rw=vote(v,u)
            d['yes']+=yes;d['weight']+=w;d['reverse_yes']+=rev;d['reverse_weight']+=rw
            common=np.minimum(self.mass[i,u],self.mass[i,v]).astype('f8')
            common*=np.minimum(self.photo[i,u],self.photo[i,v])
            d['co']+=common
            # One view, two hypotheses. Remove the V5 peak saturation factor
            # since the new weights already use actual visible contribution.
            F=common/(510.*np.maximum(vis,1))
            pos=(yes+rev)*F;neg=(w+rw-yes-rev)*F
            d['same']+=pos;d['split']+=neg;d['sq']+=(pos+neg)**2
        d['n_eff']=(d['same']+d['split'])**2/np.maximum(d.pop('sq'),1e-30)
        return d
