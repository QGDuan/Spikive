"""Evaluate whether a purely geometric post-filter helps. No reference IDs enter refine()."""
from w10base import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def refine(ids,adj):
    # Seed membership, local support and propagation are measured in the shared physical graph.
    n=len(adj);member=np.zeros(n,bool);member[ids]=True;idx=np.full(n,-1,'i4');idx[ids]=np.arange(len(ids))
    yield 'pulse',ids
    for k in (4,12):
        nb=idx[adj[ids,:k]];i,j=np.nonzero(nb>=0)
        graph=csr_matrix((np.ones(len(i),'f4'),(i,nb[i,j])),shape=(len(ids),len(ids)))
        _,labels=connected_components(graph,directed=False)
        comp=ids[labels==labels[0]]
        yield 'seed_cc'+str(k),comp
        if k==4:
            sizes=np.bincount(labels)
            big=sizes*12>=len(ids)
            if sum(big)>=2 and big[labels[0]]:
                # Only count large components. Assign small fragments using agreement
                # with neighbours. Lack of local evidence leaves the fragment unassigned.
                group=labels.copy();group[~big[labels]]=-1
                for _ in range(3):
                    un=np.where(group<0)[0]
                    if not len(un):break
                    tab=idx[adj[ids[un]]];L=np.where(tab>=0,group[tab],-1)
                    values=np.where(big)[0]
                    counts=(L[:,:,None]==values).sum(1)
                    group[un]=np.where(counts.max(1)>0,values[counts.argmax(1)],-1)
                ids2=ids[group==labels[0]]
            else:ids2=ids
            yield 'fragment',ids2
    # Spatial median on the inactive one-hop boundary, allowed to recruit a hole.
    near=np.unique(adj[ids].ravel());near=near[~member[near]]
    agree=member[adj[near]].sum(1)
    filled=np.r_[ids,near[agree>6]]
    yield 'fill',filled
    keep=member[adj[ids]].sum(1)>=6;keep[0]=True
    yield 'median',np.r_[ids[keep],near[agree>6]]
def measures(ids,n,m1,m0,total):
    tp=m1[ids].sum();fp=m0[ids].sum()
    return dict(iou=tp/(total+fp),precision=tp/max(tp+fp,1),recall=tp/total,points=len(ids))
def process(tag,sc):
    p=V.parent/'gsn-joint/eval/masks'
    ad=np.load(NET/sc/'geo.npz')['adj']
    n=len(ad);base=unpack(T/'combine',sc+'-geo')[1]
    qs=[r for r in csv.DictReader((V.parent/'gsn-online/metrics/archive_replay_relief.csv').open(encoding='utf-8-sig'))if r['scene']==sc]
    rows=[];items=[(i,q)for i,q in enumerate(qs)if q['direction']=='A'and q['click']=='0']
    name={i['idx']:i['name']for i in json.loads((V/'ray/examples6.json').read_text())[sc]}
    for t in TEACHERS:
        src=V/f'general10/ids/{sc}_{t}_{tag}.npz'
        if not src.exists():continue
        b=np.load(src);flat,offset=b['ids'],b['offsets']
        for i,q in items:
            region=list(refine(flat[offset[i]:offset[i+1]],ad))
            for v in cams[sc]:
                frame=v['view'];m=p/f"{sc}_{q['idx']}_{frame}.npz"
                if not m.exists():continue
                gt=np.load(m)['gt'].astype(bool).ravel()
                hit=base['pick'+str(frame)]
                assert gt.shape==hit.shape
                pos=np.bincount(hit[gt&(hit>=0)],minlength=n);neg=np.bincount(hit[(~gt)&(hit>=0)],minlength=n)
                for kind,ids in region:
                    rows.append(dict(scene=sc,teacher=t,direction=q['direction'],idx=q['idx'],name=name[int(q['idx'])],view=frame,kind=kind,**measures(ids,n,pos,neg,gt.sum())))
    return rows
if __name__=='__main__':
 tag=sys.argv[1]
 result=[]
 for sc in sys.argv[2:]or SCENES:result.extend(process(tag,sc))
 write('graph10_'+tag,result)
 for kind in sorted(set(r['kind']for r in result)):
    valid=[r for r in result if r['kind']==kind]
    print(kind,len(valid),*[round(np.mean([r[k]for r in valid]),4)for k in ('iou','precision','recall')],flush=True)
