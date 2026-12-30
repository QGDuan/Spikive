"""Compare actual browser clicks with the pre-existing partial vocabulary audit."""
import csv,json,statistics
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
metrics=root/'metrics'
MATCH={'上罐':151,'左示宽灯':156,'右示宽灯':156,'左前灯':156,'右前灯':156,'前挡风玻璃':159,'前车牌':155,
'红色手柄':157,'桌上深色小盒':42,'浅色笔记本':68,'桌下黑色圆球':120,'盆景花盆':126,'蓝色座椅靠背':20,
'左侧铭牌':44,'正面铭牌':44,'右侧树干':158,'马雕塑':133,'底座正面':41,'底座侧面':41,
'花瓶':136,'干花':67,'左侧雕像':133,'门':15,'圆桌面':16,'门左侧木墙':1,
'左拖鞋':152,'右拖鞋':152,'金属碗':154,'红靠枕':40,'脚凳坐垫':40,'黑音箱':153,'单人椅':31,'深色地毯':29}
def assign(name):
 return 9 if name.startswith('窗 ') else MATCH.get(name,0)
def median(xs):return statistics.median(xs)
def pct(xs,p):
    v=sorted(xs)
    return v[int((len(v)-1)*p+.5)]
def save(name,rows):
    with (metrics/name).open('w',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def audit():
    q=json.loads((metrics/'web10_clicks.json').read_text());assert not q['errors']
    cases=json.loads((root/'ray/examples6.json').read_text())
    labels=json.loads((root/'code/native10_vocab.json').read_text())
    names={(s,c['idx']):c['name']for s in cases for c in cases[s]}
    main=[];speed=[]
    assert len(q['records'])==272
    for t in ['sam1','sam2','dinov3','radio']:
        rows=[r for r in q['records']if r['teacher']==t]
        assert len(rows)==68 and len({r['pid']for r in rows})==8
        for r in rows:
            assert r['angle'] and r['screen']==(t=='radio')
            assert str(r['name'])==r['scene']+'/'+t+'.ply'
            if t!='radio'or r['idx']=='free':continue
            name=names[r['scene'],r['idx']]
            expected=assign(name);top=r.get('top',[])
            hits=[item['key'] for item in top]
            rank=hits.index(expected)+1 if expected and expected in hits else None
            main.append(dict(scene=r['scene'],idx=r['idx'],name=name,expected=labels[str(expected)]['zh']if expected else '',predicted=top[0]['name']if hits else '',rank_at_5=rank,cosine=top[0]['cos']if top else None,margin=r.get('margin'),n=r['count'],observed=r.get('support',0),semantic_ms=r.get('semMs')))
        for field in ['ms','pulse']+(['semMs']if t=='radio'else []):
            xs=[r[field]for r in rows if field in r and r[field]!=None]
            assert len(xs)>0
            speed.append(dict(teacher=t,component=field,median=median(xs),p95=pct(xs,.95),n=len(xs),simd=sum(r['engine']=='simd' for r in rows)))
    save('web10_semantic.csv',main);save('web10_runtime.csv',speed)
    semantic=[]
    for g in ['all','without_scan24',*list(cases)]:
        items=[r for r in main if (g=='all'or r['scene']==g or (g=='without_scan24' and r['scene']!='scan24'))and r['expected']]
        if items:semantic.append(dict(scene=g,labels=len(items),first=sum(r['rank_at_5']==1 for r in items),top3=sum(0<(r['rank_at_5']or 9)<=3 for r in items)))
    assert len(main)==60 and semantic[0]['labels']==56
    save('web10_labels.csv',semantic)
    print(semantic)
def speed():
    d=json.loads((metrics/'web10_load.json').read_text());out=[]
    for v in [9,10]:
        for phase in ('cold','repeat','sam2','return'):
            rows=[r for r in d['out']if r['phase']==phase and r['revision']==v]
            out.append(dict(revision=v,phase=phase,first=median([r.get('first',0)for r in rows]),ready=median([r['ready']for r in rows]),bytes=median([r['bytes']for r in rows]),trials=len(rows)))
    save('web10_speed.csv',out)
if __name__=='__main__':audit();speed()
