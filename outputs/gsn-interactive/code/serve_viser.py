"""Render one snapshot in the project's own Viser viewer. No training or GPU needed."""
import argparse, json,time,sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from core.viewer.gsn_plugin import GSNViewer,Snapshot
from core.viewer.adapters import GaussianViewerPayload

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',default='scan97',choices=[q.stem for q in sorted((ROOT/'models').glob('*.npz'))])
    p.add_argument('--mode',default='bank',choices=Snapshot.MODES)
    p.add_argument('--scale',type=int,choices=(0,1,2),default=1)
    p.add_argument('--port',type=int,default=8085)
    p.add_argument('--smoke',action='store_true',help='Publish one snapshot and simulate a known ray, then close')
    args=p.parse_args()
    file=ROOT/'models'/f'{args.scene}.npz'
    with np.load(file) as z:
        xyz=z['xyz'];axes=z['axes']
        cov=axes@axes.transpose(0,2,1)+np.eye(3,dtype='f4')[None]*1e-8
        rgb=z['rgb'].astype('f4')/255.
        payload=GaussianViewerPayload(centers=xyz,covariances=cov,colors=rgb,
                 opacities=z['opacity'].astype('f4').reshape(-1,1)/255.,
                 indices=np.arange(len(xyz),dtype='i4'),rgb_colors=rgb)
    packet=(ROOT/'app/data'/f'{args.scene}.js').read_text()
    meta=json.JSONDecoder().raw_decode(packet,len('window.loadGSN('))[0]
    del packet
    source=meta['views'][0]
    center=np.asarray(meta['center'])
    camera=np.asarray(source['origin'])
    rel=float(np.linalg.norm(camera-center))
    viewer=GSNViewer.from_config(dict(enabled=True,host='127.0.0.1',port=args.port,
        gsn_snapshot=file,gsn_mode=args.mode,gsn_scale=args.scale,show_point_overlay=False,
        selection_point_size=rel*.0025,enable_picking=True))
    server=viewer.server
    try:
        @server.on_client_connect
        def position(client):
            client.camera.position=camera
            client.camera.up_direction=-np.asarray(source['rot']).reshape(3,3)[1]
            client.camera.look_at=center
            client.camera.fov=float(2*np.arctan(.5*source['h']/source['k'][1]))
        viewer._last_payload=payload
        viewer._last_payload_stats=viewer._payload_stats(payload)
        viewer._republish_last_payload()
        print(f'{args.scene} · {args.mode} · {len(xyz)} Gaussians · Shift + click to select',flush=True)
        if args.smoke:
            seed=meta['points'][0]['seed']
            viewer._handle_scene_click(SimpleNamespace(ray_origin=camera,ray_direction=xyz[seed]-camera))
            ids=viewer.selection.selected_indices
            print('Published selection',ids[:1],len(ids),flush=True)
            assert viewer._gaussian_splats_handle is not None and viewer._selection_overlay_handle is not None
            assert ids and ids[0]==seed
            if args.scene=='scan97' and args.mode=='bank':assert len(ids)==[4589,8938,13762][args.scale]
            print('PASS')
        else:
            while True:time.sleep(1)
    except KeyboardInterrupt:pass
    finally:
        viewer.close();server.stop()
if __name__=='__main__':main()
