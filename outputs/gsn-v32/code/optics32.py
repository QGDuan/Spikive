"""Official Mip-NeRF 360 PINHOLE and measured TT RADIAL in the existing world coordinate system."""
from surface import *
import zlib
from functools import lru_cache
from PIL import Image
N=Path(__file__).resolve().parents[1];L=N/'lens';A=N/'data'
models=read(A/'calibration.json');radial=read(L/'radial.json')
caps={r['scene']:int(float(r['conservative_cap_width']))for r in csv.DictReader((A/'native_check/optics.csv').open())}
mipindex=read(L/'source/mip_index.json')
def istt(s):return s in radial
def reference(s):
    p,c=read_plan(s)
    for k,v in read(A/('d_'+s)/'camera_final.json')['cameras'].items():c[int(k)]=v
    h=CONFIG['d_'+s];train=sorted(int(k)for k in models[s]['train'])
    assert set(c)==set(train+h['held']+h['unused'])
    return p,c,train,h['held']+h['unused']
def verified(s):
    if istt(s):return True
    path=L/'align'/s/'camera.json'
    if not path.is_file():return False
    if s=='bicycle':
        return len(list((L/'official'/s/'images_2').glob('*.JPG')))==len(read(path)['cameras'])
    return True
def prepare(s,train=True):
    p,c,previous,test=reference(s)
    if istt(s):
        keys=previous if train else test
        out={}
        for i in keys:
            row=c[i];name=row.get('raw_name',row['name'])
            out[i]=dict(row,view=i,path=str(Path(models[s]['root'])/name),raw_name=name,extrinsic='world',source='TT/SIMPLE_RADIAL→RADIAL')
        return p,out
    src=read(L/'align'/s/'camera.json')
    assert src['finished'] and set(src['held']+src['unused'])==set(test)
    assert set(src['fit_train'])<=set(previous)
    keys=src['train']if train else test
    assert not set(src['train'])&set(test)
    matches=read(L/'source/mip.json')['match'][s]
    base=max(matches,key=lambda k:matches[k]['exact'])
    assert matches[base]['exact']==matches[base]['local']
    if s=='bicycle':base='images_2'
    out={}
    for i in keys:
        ori=src['cameras'][str(i)]
        name=ori['raw_name']
        path=(L/'official'/s/base/name)if s=='bicycle'else (Path(models[s]['root'])/name)
        member=f'{s}/{base}/{name}'
        assert member in mipindex and path.is_file(),path
        if i in c:
            assert c[i].get('raw_name',c[i]['name'])==name
            # Keep the deployed gauge, including its small nonrigid drift. Never move a scored camera
            # to hide that drift. Official pose-aligned measurements are reported separately.
            r,t=c[i]['R'],c[i]['T'];source='world'
        else:
            assert train
            r,t=ori['R'],ori['T'];source='official_sim3'
        out[i]=dict(ori,R=r,T=t,view=i,extrinsic=source,source=member,path=str(path),crc32=mipindex[member]['crc'])
    assert len(set(r['raw_name']for r in out.values()))==len(out)
    return p,out
@lru_cache(maxsize=4)
def grid(s,width):
    m=models[s];_,w,h,f,cx,cy,k=m['native'];_,u,v,fx,fy,px,py=m['rect']
    opt=radial[s];a,k1,k2=opt['fit']if opt['selected']else opt['initial']
    iw=int(min(w,width,caps[s]));ih=round(iw*v/u)
    # Use a common centered rectilinear viewport. Increase focal length only as far as required
    # to keep every mapped pixel inside the calibrated sensor, no border replication.
    def edge(z):
        x,y=np.meshgrid(np.linspace(0,(iw-1)/2,40),np.linspace(0,(ih-1)/2,40))
        x=x/(fx*iw/u*z);y=y/(fy*ih/v*z);d=x*x+y*y
        q=a*(1+k1*d+k2*d*d)
        return bool((x*q).max()<=cx-.51 and (y*q).max()<=cy-.51)
    lo=1.;hi=1.06
    assert edge(hi)
    for _ in range(20):
        z=(hi+lo)*.5
        if edge(z):hi=z
        else:lo=z
    z=1. if edge(1.)else hi
    K=[fx*iw/u*z,fy*ih/v*z,iw/2,ih/2]
    camera=np.array([[a,0,cx-.5],[0,a,cy-.5],[0,0,1.]])
    rect=np.array([[K[0],0,K[2]-.5],[0,K[1],K[3]-.5],[0,0,1.]])
    x,y=cv2.initUndistortRectifyMap(camera,np.array([k1,k2,0.,0.]),None,rect,(iw,ih),cv2.CV_32FC1)
    assert 0<=x.min() and x.max()<w-1 and 0<=y.min() and y.max()<h-1
    return x,y,K,z,[a,k1,k2]
def sensor(s,r,width):
    path=Path(r['path']);raw=path.read_bytes()
    im=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=im.shape[:2]
    if istt(s):
        assert [w,h]==models[s]['native'][1:3]
        x,y,K,z,params=grid(s,width)
        sigma=.5*math.sqrt(max(0,(w/x.shape[1])**2-1))
        if sigma>.1:im=cv2.GaussianBlur(im,(0,0),sigma)
        rgb=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        model='RADIAL'
    else:
        assert zlib.crc32(raw)==r['crc32'],path
        u,v=r['size']
        ow=min(w,width);oh=round(h*ow/w)
        K=[r['K'][j]*[ow/u,oh/v][j%2]for j in range(4)]
        assert np.allclose(K[2:],[ow/2,oh/2])
        rgb=cv2.resize(im,(ow,oh),interpolation=cv2.INTER_AREA)if ow!=w else im
        z=1.;params=list(r['K']);model='PINHOLE'
    rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
    size=list(rgb.shape[1::-1])
    q=dict(view=r['view'],R=r['R'],T=r['T'],size=size,K=K,path=str(path),raw_name=r['raw_name'],name=r['raw_name'],source=r['source'],
           image_size=[w,h],model=model,calibrated_params=params,safe_zoom=z,extrinsic=r['extrinsic'],
           official_image_id=r.get('official_image_id'),file_sha=sha(raw),rgb_sha=sha(rgb))
    return rgb,q
if __name__=='__main__':
    for s in sorted(radial):
        print(s,[(w,grid(s,w)[0].shape,round(grid(s,w)[3],6))for w in (512,1360,1920)])

