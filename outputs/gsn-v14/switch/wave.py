"""Restore the original amber wave over the exact camera hit and activation order."""
from pathlib import Path
import sys
d=Path(sys.argv[1]);path=d/'play12.js'
s=path.read_text()
def sub(old,new):
 global s
 assert s.count(old)==1,(s.count(old),old)
 s=s.replace(old,new)
def commit():
 tmp=path.with_suffix('.changed');tmp.write_text(s);tmp.replace(path)
# Permit applying the playback-control fix to an existing copy, preserving
# unrelated changes to the rest of the viewer.
if "if(playing){stop();return}" in s:
 sub("if(playing){stop();return}", """if(playing){stop();queue();return}
 if(animation14)finish14();""")
if "function pulse14(data){" in s:
 commit()
 sys.exit()
sub("const count=()=>result?.waves[Number($('wave').value)]||0;","const count=()=>result?.waves[animation14?lastWave():Number($('wave').value)]||0;")
sub('function stop(){clearTimeout(loop);',(Path(__file__).parent/'wave.js').read_text()+"\nfunction stop(){finish14();clearTimeout(loop);")
sub(" $('wave').setAttribute('aria-valuetext',$('wave-count').textContent);\n paint();queue()", """ $('wave').setAttribute('aria-valuetext',$('wave-count').textContent);
 if(t>=lastWave())clearFront14();
 paint();queue()""")
sub(" if(complete&&picture12!==epoch)", """ if(complete&&!animation14&&result&&Number($('wave').value)<lastWave())front14(Number($('wave').value));
 if(complete&&picture12!==epoch)""")
sub(" if(isolated)pose()\n}\nfunction replay()"," if(isolated)pose();\n pulse14(data)\n}\nfunction replay()")
sub("$('wave').oninput=()=>{stop();show(Number($('wave').value))};","$('wave').oninput=()=>{const t=Number($('wave').value);stop();show(t)};")
sub("function reset12(){","function reset12(){\n finish14();")
sub('function move(){','function move(){\n finish14();')
sub("window.addEventListener('resize',()=>{queue();", "window.addEventListener('resize',()=>{finish14();queue();")
sub("$('overlay').onchange=paint;","$('overlay').onchange=()=>{finish14();paint();queue()};")
sub("function photoZoom(z,focus){","function photoZoom(z,focus){\n finish14();")
sub('if(start.drag&&px.z>1){','if(start.drag&&px.z>1){\n   finish14();')
sub('function pose(){','function pose(){\n finish14();')
sub("function magnify(z,e){", "function magnify(z,e){\n finish14();")
sub("function click3d(e){", "function click3d(e){\n finish14();")
sub("$('shRender').onclick=()=>{", "$('shRender').onclick=()=>{\n finish14();")
sub("if(!model||!vertices||!frame){cctx.clearRect", "if(!model||!vertices||!frame){clearFront14();cctx.clearRect")
sub("const complete=!quick&&!model.preview;", "const complete=!quick&&!model.preview;\n if(!complete)clearFront14();")
sub("$('save').onclick=()=>{\n stop();", "$('save').onclick=()=>{\n stop();if(result&&Number($('wave').value)!==lastWave())show(lastWave());")
sub("$('snapshot').onclick=()=>{\n stop();paint();", "$('snapshot').onclick=()=>{\n stop();if(result&&Number($('wave').value)!==lastWave())show(lastWave());paint();")
commit()
