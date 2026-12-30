import json,base64,zipfile,sys,shutil,hashlib
from pathlib import Path
dist=Path(sys.argv[1]);site=sys.argv[2].rstrip('/')+'/'
lab=Path(__file__).resolve().parents[1]
out=lab/'offline';out.mkdir(parents=True,exist_ok=True)
web=lab.parent/'gsn-web'
def bundle(stem,files,doc):
    with zipfile.ZipFile(stem,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as f:
        for p in sorted(files.rglob('*')):
            if p.is_file():f.write(p,p.relative_to(files).as_posix())
        f.writestr('使用说明.txt',doc)
    with zipfile.ZipFile(stem) as f:assert f.testzip() is None
    print(stem.name,stem.stat().st_size,flush=True)
for p in sorted(dist.rglob('*')):
    if not p.is_file():continue
    q=out/p.relative_to(dist);q.parent.mkdir(exist_ok=True,parents=True)
    if p.suffix=='.bin':
        q.with_suffix('.bin.js').write_text('supplyPart("./'+p.relative_to(dist).as_posix()+'","'+base64.b64encode(p.read_bytes()).decode()+'");')
    elif p.name in ('context.js','engine.js'):
        q.write_text(p.read_text().replace('await fetch(', 'await packageFetch('))
    elif p.name=='index.html':
        q.write_text(p.read_text().replace('<script src="catalog.js">','<script src="offline.js"></script><script src="catalog.js">').replace('复制当前地址可分享对应场景','离线场景文件和网页应放在一起'))
    elif p.name in ('theory.html','theory.js'):
        q.write_text(p.read_text().replace('href="./"', 'href="./index.html"').replace('./?scene=','./index.html?scene='))
    else:shutil.copy2(p,q)
shutil.copy2(lab/'code/offline.js',out/'offline.js')
# Stand-alone report with full-resolution imagery embedded. Offline links open its sibling viewer.
doc=(out/'theory.html').read_text()
doc=doc.replace('href="./index.html','href="./offline/index.html')
doc=doc.replace('<link rel="icon" href="mark.svg">','')
doc=doc.replace('<link rel="stylesheet" href="theory.css">','<style>'+(out/'theory.css').read_text()+'</style>')
js=(out/'theory.js').read_text().replace('./index.html?scene=', './offline/index.html?scene=')
study=out/'study'
data=[(study/'results.js').read_text()]+[p.read_text() for p in sorted(study.glob('*.js')) if p.name!='results.js']
doc=doc.replace('<script src="study/results.js"></script><script src="theory.js"></script>','<script>'+'\n'.join(data)+'\n'+js+'</script>')
(lab/'GSN-Lab.html').write_text(doc)
print('local ready',flush=True)
common='默认是 scan97 的真实双罐。点选三维高斯，或从照片选择目标，切换相机检查分割。解码菜单里可用神经门控补全、同拍脉冲和 KNN 等。普通 PLY 仍按文件内属性运行。\n'
bundle(web/'GSN-Web-RealScenes.zip',dist,'本包用于静态网站。解压后在该目录执行 python3 -m http.server 8785 --bind 127.0.0.1 ，用浏览器打开 http://127.0.0.1:8785/ 。\n'+common+'在线地址 '+site+'\n')
bundle(lab/'GSN-Offline.zip',out,'请完整解压，在新版 Chrome 或 Edge 打开 index.html。双击 theory.html 可查看原理与实验。无需启动服务。\n'+common)
