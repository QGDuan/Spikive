#!/bin/bash
cd "$(dirname "$0")"/..
date '+%T'
tail -2 logs/train.log
echo train: $(grep -c ^DONE logs/train.log) lift: $(grep -c ^DONE logs/lift.log) pulse: $(find pulse/checks -name '*_U15.json'|wc -l)
du -sh /dev/shm/gsn15/* |xargs
df -h . /dev/shm|tail -2
LD_LIBRARY_PATH="$PWD/../../work/nvlib/lib/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH" python3 - <<'PY'
import ctypes as c
d=c.CDLL('libnvidia-ml.so.1');d.nvmlInit_v2()
h=c.c_void_p();d.nvmlDeviceGetHandleByIndex_v2(0,c.byref(h))
m=(c.c_ulonglong*3)();u=(c.c_uint*2)()
d.nvmlDeviceGetMemoryInfo(h,c.byref(m));d.nvmlDeviceGetUtilizationRates(h,c.byref(u))
print('GPU',u[0],'% free',round(m[1]/2**30,2),'GiB')
PY
