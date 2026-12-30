"""Replay the unmodified train22.run in a separate output namespace."""
import train22
from train22 import setup,torch,MIB,J,R
from data15 import read
driver=setup()
torch.cuda.set_per_process_memory_fraction(2900*MIB/torch.cuda.get_device_properties(0).total_memory)
prior=[r for r in read(J/'metrics/sam1_train.csv') if r['scene']=='horse']
new=read(J/'horse/metrics/sam1_train.csv')
assert len(prior)==len(new)==15
for a,b in zip(prior,new):
    for k in ('scene','view','teacher','rgb','weight','native','encoder','grid'):
        assert a[k]==b[k]
# get_data belongs to native21; it continues to read the validated training grids.
# emit belongs to train22 and writes only to the dedicated horse namespace.
train22.R=R/'horse'
train22.run('horse','sam1',30000,J/'horse/metrics')
