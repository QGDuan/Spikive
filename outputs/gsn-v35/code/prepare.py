"""Build the original V6 surface integrator with one extra output, the V12 peak-pixel address."""
from common35 import *
import subprocess
src=O/'gsn-joint/code/teacher6_surface.cpp';inc=O/'gsn-interactive/code/frozen'
code=src.read_text().replace('double* summary) {','double* summary,uint16_t* xy) {')
old='peak[last]=std::max(peak[last],e.weight);'
assert code.count(old)==1
code=code.replace(old,'if(e.weight>=peak[last]){xy[2*last]=step*(e.pixel%cols)+step/2;xy[2*last+1]=step*(e.pixel/cols)+step/2;}\n        '+old)
cpp=Q/'code/surface35.cpp';cpp.write_text(code)
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(inc),str(cpp),'-o',str(K/'surface.so')],check=True)
subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',str(X/'code/self12_tree.cc'),'-o',str(K/'heat/tree.so')],check=True)
for p in ['gsn-features','gsn-v11','models','eval/features','stages']:(K/p).mkdir(exist_ok=True)
save(K/'gsn-features/plan.json',plan)
if not (K/'gsn-v11/ply').exists():(K/'gsn-v11/ply').symlink_to(K/'ply')
save(Q/'metrics/plan.json',plan)
