from pathlib import Path
root=Path(__file__).resolve().parent.parent/'ray'
def edit(name,fun):
    p=root/name
    s=fun(p.read_text())
    assert '点径'not in s and "$('size')"not in s
    tmp=p.with_suffix('.part');tmp.write_text(s);tmp.replace(p)
edit('index.html',lambda s:''.join(x for x in s.splitlines(True)if 'class="tools radius"'not in x))
edit('play12.js',lambda s:s.replace("panY,$('size').value,cloud.clientWidth","panY,cloud.clientWidth").replace("size:Number($('size').value)","size:3").replace("$('size').oninput=()=>{move();queue()};\n",""))
edit('studio9.css',lambda s:''.join(x for x in s.splitlines(True)if not x.lstrip().startswith('.radius')).replace('.semanticRow,.statebox,.radius{','.semanticRow,.statebox{').replace('.viewportBottom{inset:auto 20px 18px}', '.viewportBottom{inset:auto 20px 18px;justify-content:flex-end}'))
