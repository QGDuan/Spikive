"""Compare the old, same-seed repaired checkpoint from paired.py to mass ablation."""
from long_contacts import sample,update_table, RUN,LAB
from dtu_scene import config
from compile_tokens import table
import hashlib,json,sys,torch,shutil
def build(sc,kind):
    folder=RUN/f'rbf/long/{kind}/{sc}'
    if kind=='fixed':
        # This checkpoint already ran the paired 1,500-step schedule.
        old=RUN/'paired/repaired'/sc
        meta=json.loads((old/'meta.json').read_text())
        folder.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(old/'config.json',folder/'config.json')
        (folder/'training.json').write_text(json.dumps(dict(checkpoints=[1500],source=str(old),init_sha256=meta['initial_sha256'])))
        if not (folder/'gs_model').exists():(folder/'gs_model').symlink_to(old/'gs_model')
    cfg=config(folder/'config.json')
    torch.set_num_threads(1)
    sample(kind,sc,folder,cfg,1500,1800)
    update_table(folder,kind,sc)
if __name__=='__main__':build(sys.argv[1],sys.argv[2])
