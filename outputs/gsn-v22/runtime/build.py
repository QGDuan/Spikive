"""Specialize the exact same U20 trajectory, preserving each event's original class."""
from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
C=D.parent/'code'
P=D.parents[1]/'gsn-v21/runtime'
def adapt(file,src,edits):
    a=src.read_text()
    for old,new in edits:
        assert old in a,old
        a=a.replace(old,new)
    (D/file).write_text(a)
adapt('march.cpp',P/'march.cpp',[('args[40];size_t length=40','args[43];size_t length=43'),('auto stats=inp.u32(14);','auto stats=inp.u32(14);auto fired=inp.u8(n);'),
       ('if(M>0&&U>=0)same++;else cross++;','if(M>0&&U>=0){same++;fired[j]=1;}else{cross++;fired[j]=2;}')])
adapt('nativegate.cjs',P/'nativegate.cjs',[('charge21,stats21);','charge21,stats21,firing22);'),
      ('const params21=arch.model.wbCentered;', 'const firing22=new Uint8Array(n);const params21=arch.model.wbCentered;')])
adapt('nativebase.cjs',P/'nativebase.cjs',[('closed21(j){return','firing22,closed21(j){return')])
adapt('nativefield.cjs',C/'recurrent.cjs',[("require('./prior.cjs')","require('../code/prior.cjs')"),("require('./base22.cjs')","require('./nativebase.cjs')")])
adapt('native.cjs',D/'once.cjs',[("require('../code/field22.cjs')","require('./nativefield.cjs')")])
subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fPIC','-fno-fast-math','-Wall','-Wextra',
                '-shared','-I/usr/include/node',D/'march.cpp','-o',D/'march.node'],check=True)
adapt('nativeC.cjs',D.parent/'confirm/code/fieldC.cjs',[
     ("require('../../code/prior.cjs')","require('../code/prior.cjs')"),
     ("require('../../code/base22.cjs')","require('./nativebase.cjs')"),
     ("require('./local.cjs')","require('../confirm/code/local.cjs')")])
adapt('nativeR.cjs',D.parent/'rate/code/fieldR.cjs',[
     ("require('../../code/prior.cjs')","require('../code/prior.cjs')"),
     ("require('../../code/base22.cjs')","require('./nativebase.cjs')"),
     ("require('../../confirm/code/local.cjs')","require('../confirm/code/local.cjs')"),
     ("require('./rate.cjs')","require('../rate/code/rate.cjs')")])
