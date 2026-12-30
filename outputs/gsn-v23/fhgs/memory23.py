"""Observe NVIDIA driver memory. Only the summed numbers are recorded, without unrelated process names."""
import ctypes as C
from pathlib import Path
import csv,datetime,sys,time
class Memory(C.Structure):
    _fields_=[('total',C.c_uint64),('free',C.c_uint64),('used',C.c_uint64)]
class Process(C.Structure):
    _fields_=[('pid',C.c_uint32),('memory',C.c_uint64),('instance',C.c_uint32),('compute',C.c_uint32)]
J=Path(__file__).resolve().parent
def snapshot():
    lib=C.CDLL('libnvidia-ml.so.1')
    assert lib.nvmlInit_v2()==0
    device=C.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(0,C.byref(device))==0
    mem=Memory(); assert lib.nvmlDeviceGetMemoryInfo(device,C.byref(mem))==0
    count=C.c_uint32(256);group=(Process*256)()
    assert lib.nvmlDeviceGetComputeRunningProcesses_v3(device,C.byref(count),group)==0
    own=[]
    for p in group[:count.value]:
        try:
            if (Path('/proc')/str(p.pid)/'cwd').resolve()==J:own.append(p.memory)
        except OSError:continue
    assert lib.nvmlShutdown()==0
    divisor=2**20
    return datetime.datetime.now().astimezone().isoformat(),len(own),sum(own)/divisor,mem.free/divisor,mem.total/divisor
if __name__=='__main__':
    if '--loop' not in sys.argv:print(snapshot())
    else:
        out=J/'logs/gpu.csv'
        if not out.exists():out.write_text('time,own_processes,own_mib,free_mib,total_mib\n')
        for _ in range(1440):
            if (J/'measure/Frozen30/scan97_sam1.json').exists() and (J/'measure/Frozen30/horse_sam1.json').exists():break
            r=snapshot()
            with out.open('a')as f:csv.writer(f).writerow(r)
            if r[2]>7000:print('Memory warning',r,flush=True)
            time.sleep(5)

