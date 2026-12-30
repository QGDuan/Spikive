from pathlib import Path
p=Path('code/surface.py');t=Path('code/surface_pilot.py').read_text()
t=t.replace("def getframes(s,vs):",'''def addframes(s,cams,frames):
    info=read(N/'data'/('d_'+s)/'camera.json')
    assert info['finished']
    names={c['name'].split('.')[0]for c in cams.values()}
    hashes={c['file_sha'] for c in cams.values()}
    count=0
    for idx,a in info['cameras'].items():
        v=int(idx);path=Path(a['path'])
        assert v>=10000 and v not in cams and path.stem not in names and a['file_sha'] not in hashes
        assert sha(path.read_bytes())==a['file_sha']
        x=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        w,h=a['size'];assert x.shape==(h,w,3)
        sz=[512,round(512*h/w)]
        b=dict(a,size=sz,K=[a['K'][0]*512/w,a['K'][1]*sz[1]/h,256.,sz[1]/2])
        frames[v]=[cv2.resize(x,tuple(sz),interpolation=cv2.INTER_AREA),x,a]
        cams[v]=b;count+=1
    assert count==info['registered']
def getframes(s,vs,expand=False):''').replace('frames=calibrated(s,c,p,vs)','frames=calibrated(s,c,p,vs)\n    if expand:addframes(s,c,frames)')
t=t.replace("p,frames=getframes(s,views)","p,frames=getframes(s,views,args.expand)\n    views=sorted(frames)")
t=t.replace("if i%250==0","if i%250==0").replace("parser.add_argument('--out'","parser.add_argument('--expand',action='store_true')\n    parser.add_argument('--out'")
p.write_text(t)
