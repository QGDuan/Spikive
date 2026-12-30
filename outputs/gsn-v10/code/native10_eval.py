"""Evaluate clicks post hoc. Uses prior partial labels only to mark a retrieval as correct."""
from pathlib import Path
import csv,json,struct,zlib,numpy as np,sys
from native10_embed import assets,model,root
MATCH={'上罐':151,'左示宽灯':156,'右示宽灯':156,'左前灯':156,'右前灯':156,'前挡风玻璃':159,'前车牌':155,
'红色手柄':157,'桌上深色小盒':42,'浅色笔记本':68,'桌下黑色圆球':120,'盆景花盆':126,'蓝色座椅靠背':20,
'左侧铭牌':44,'正面铭牌':44,'右侧树干':158,'马雕塑':133,'底座正面':41,'底座侧面':41,
'花瓶':136,'干花':67,'左侧雕像':133,'门':15,'圆桌面':16,'门左侧木墙':1,
'左拖鞋':152,'右拖鞋':152,'金属碗':154,'红靠枕':40,'脚凳坐垫':40,'黑音箱':153,'单人椅':31,'深色地毯':29}
def assign(name):
 return 9 if name.startswith('窗 ') else MATCH.get(name,0)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def bank(sc):
    meta=json.loads((model/f'radio3d_{sc}.json').read_text())
    raw=zlib.decompress((root/'ray'/meta['parts'][0]).read_bytes())
    n,k,d=struct.unpack_from('<III',raw)
    if meta.get('bits')==4:
        a=np.frombuffer(raw,'u1',k*d//2,12+8*d)
        x=unit(np.stack((a&15,a>>4),-1).reshape(k,d)*np.frombuffer(raw,'<f4',d,12+4*d)+np.frombuffer(raw,'<f4',d,12))
        return np.frombuffer(raw,'<u2',n,len(raw)-2*n),x
    x=unit(np.frombuffer(raw,'i1',k*d,12+4*d).reshape(k,d)*np.frombuffer(raw,'<f4',d,12))
    return np.frombuffer(raw,'<u2',n,12+4*d+k*d),x
def test(tag):
    fixture=json.loads((root/'ray/examples6.json').read_text())
    prompts=list(csv.DictReader((root.parent/'gsn-online/metrics/archive_replay_relief.csv').open(encoding='utf-8-sig')))
    table=json.loads((root/'code/native10_vocab.json').read_text())
    rows=[]
    for sc,items in fixture.items():
        queries=[r for r in prompts if r['scene']==sc]
        fields=np.load(root/f'general10/ids/{sc}_radio_{tag}.npz')
        offsets=fields['offsets'];assert len(queries)+1==len(offsets)
        codes,x=bank(sc)
        text=np.load(model/'radio_text.npz')['emb']
        for i,q in enumerate(queries):
            if q['direction']!='A' or int(q['click'])!=0:continue
            obj=next(z for z in items if z['idx']==int(q['idx']))
            gt=assign(obj['name'])
            ids=fields['ids'][offsets[i]:offsets[i+1]]
            c=codes[ids];seen=int((c>0).sum())
            counts=np.bincount(c,minlength=len(x)+1)[1:].astype('f4')
            feature=unit(counts@x)
            m=text@feature
            rank=(-m).argsort()+1
            y=rank[0] if seen else 0
            rows.append(dict(scene=sc,idx=q['idx'],name=obj['name'],expect=table[str(gt)]['zh'],got=table[str(y)]['zh'],
              top='|'.join(table[str(v)]['zh']for v in rank[:5]) if seen else '',seen=seen,n=len(ids),rank=int(np.where(rank==gt)[0][0])+1 if gt and seen else 0,cos=float(m.max()),gap=float(m[rank[0]-1]-m[rank[1]-1])))
    assert len(rows)==60
    with (root/f'metrics/native10_{tag}.csv').open('w',encoding='utf-8-sig')as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    print(tag,len(rows),[(k,sum(0<row['rank']<=k for row in rows)) for k in [1,3,5,10]],'of',sum(row['expect']!=table['0']['zh']for row in rows),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:test(tag)
