"""Validate principal point vs integer centre crop and the encoded ray, per image."""
from base34 import *
from libs.colmap import colmap
import csv
def audit():
 manifest=read(N/'ray/bench33.json')
 data=json.loads((N/'ray/boot33.js').read_text().splitlines()[0].split('=',1)[1][:-1])
 rows=[]
 for s in dtu:
  key='d_'+s;p,cams=op.read_plan(s);d=Path(p['base']).parent
  if not (d/'cameras.bin').is_file():d=d/'sparse'
  byname={v.name:v for v in colmap.read_images_binary(d/'images.bin').values()}
  source=colmap.read_cameras_binary(d/'cameras.bin')
  inp=read(baseline(s)/'input.json');meta=read(baseline(s)/'sam2.json')
  assert meta['geometry_sha']==manifest['surfaces'][key]
  ui={a['view']:a for a in data['catalog'][key]}
  for i,c in cams.items():
   cam=source[byname[c['name']].camera_id]
   assert cam.model=='PINHOLE'
   fx,fy,cx,cy=cam.params;u,v=cam.width,cam.height
   w,h=round(2*min(cx,u-cx)),round(2*min(cy,v-cy))
   x0,y0=round(max(0,2*cx-u)),round(max(0,2*cy-v))
   offset=[cx-x0-w/2,cy-y0-h/2]
   assert max(map(abs,offset))<=.500001
   assert set(inp['train']).isdisjoint(inp['held'])
   if i in inp['train']:
    z=inp['cameras'][str(i)]
    assert z['size']==[w,h] and np.allclose(z['K'],[fx,fy,w/2,h/2],rtol=0,atol=1.e-9)
   w0,h0=c['size']
   diff=float(np.abs(np.array(c['K'])-[fx*w0/w,fy*h0/h,w0/2,h0/2]).max())
   if i in ui:
    assert ui[i]['size']==[w0,h0] and np.allclose(c['K'],ui[i]['K'],atol=1.e-9,rtol=0)
    assert data['surfaces'][key]['native'][str(i)]==[w,h]
    for f in ['R','T']:assert np.allclose(ui[i][f],c[f],atol=1.e-9,rtol=0)
   rows.append(dict(scene=s,view=i,file=c['name'],part='train' if i in inp['train'] else 'held',ui=int(i in ui),
       sensor_camera=cam.id,w=w,h=h,fx=fx,fy=fy,dx=offset[0],dy=offset[1],ray_error_px=diff))
  rs=[r for r in rows if r['scene']==s]
  print(s,len(rs),sum(r['ui']for r in rs),max(max(abs(r['dx']),abs(r['dy'])) for r in rs),max(r['ray_error_px']for r in rs))
 with (H/'qa/dtu_cameras.csv').open('w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':audit()
