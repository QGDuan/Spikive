"""Joint hierarchy, same teacher only. Select among both candidate trees without
hard-coding image or scene identity. A double tree is still one observed camera."""
from g10_common import *
import g10_boundary
def build(sc,t):
    path=TMP/'net'/sc
    first,score=g10_boundary.go(sc,t,'locedge','native')
    second,alt=g10_boundary.go(sc,t,'locedge','localedges')
    result={'label':np.empty_like(first['label'])}
    records=[]
    for i,v in enumerate(b.plan[sc]['train']):
        raw=first[f'dict{i}'];sharp=second[f'dict{i}']
        assert raw.shape[1]==sharp.shape[1]==65
        x,y=first['label'][i],second['label'][i]
        assert np.array_equal(x>0,y>0)
        ids=x.astype('i4')*len(sharp)+y
        code,reverse=np.unique(np.r_[0,ids],return_inverse=True)
        assert len(code)<65536
        u,w=np.divmod(code,len(sharp))
        bits=np.column_stack((raw[u,2:],sharp[w,2:]))
        winner=np.zeros(len(bits),'u2')
        candidate=np.nonzero(np.unpackbits(bits,axis=1))[1].reshape(-1,12)
        strength=np.r_[score[i],alt[i]][candidate]
        winner[1:]=1+candidate[np.arange(len(strength)),strength.argmax(1)]
        empty=strength.max(1)==0
        if np.any(empty):
            fallback=raw[u[1:],:2].copy().view('u2').ravel()
            winner[1:][empty]=fallback[empty]
        D=np.column_stack((winner.view('u1').reshape(-1,2),bits))
        result[f'dict{i}']=D
        result['label'][i]=reverse[1:]
        result[f'quality{i}']=np.r_[first[f'quality{i}'],second[f'quality{i}'][1:]]
        records.append(dict(view=v,winner=sha(winner),score=sha(strength),rows=len(D),
                           fraction_second=float(np.mean(winner[reverse[1:][x>0]]>504))))
    proof(sc,t+'_dualtree',dict(scene=sc,teacher=t,records=records))
    save_npz(path/f'{t}_dualtree.npz',**result)
    print(sc,t,np.mean([r['fraction_second']for r in records]),flush=True)
if __name__=='__main__':
    for sc in SC:build(sc,sys.argv[1])
