from fields import *
from return13 import *
import csv
for sc,q in [('room',0),('lounge',0),('horse',1),('bonsai',0),('scan24',2)]:
    t='dinov3'
    src=[r for r in csv.DictReader((base/'metrics/p11_W12_views.csv').open(encoding='utf-8-sig'))if r['teacher']==t and r['scene']==sc and r['source']=='True'and r['click']=='0'and r['direction']=='A']
    m,c,M=load(sc,t);x,g=cloud(m);a=int(src[q]['picked']);b=int(src[q+1]['picked'])
    n=np.bincount(c,minlength=2048);a0=c[a];b0=c[b]
    W=M['linked']
    top=np.argsort(-W[a0].astype(float))[:10]
    print(sc,t,a0,b0,'n',n[a0],n[b0],'f sim',np.dot(x[a],x[b]))
    adj=np.fromfile(cache/f'{sc}.adj','<u4').reshape(-1,12)
    dx=np.linalg.norm(g[:,None,:3]-g[adj[:,:4],:3],axis=-1)
    rad=dx[a,3]
    G=edge_graph(m,c,W).cpu().numpy()
    for i in top[:6]:
        z=g[c==i,:3]
        avg=(z-g[a,:3])/rad;B=(z-g[b,:3])/rad
        print(i,n[i],round(G[a0,i],2),round(G[i,i],2),int(W[a0,i]),'A',np.percentile(np.linalg.norm(avg,axis=1),[10,50,90]).round(1),'B',np.percentile(np.linalg.norm(B,axis=1),[10,50,90]).round(1),'sd',round(float(np.std(z,0).sum()/rad),2))
    print('distance',np.linalg.norm(g[a,:3]-g[b,:3])/rad,'flow',*[M[j][a0,b0]for j in M])
