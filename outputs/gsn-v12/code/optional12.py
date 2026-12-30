"""Optional user-initiated preloading. Does not change the click path."""
from pathlib import Path
import shutil
C=Path(__file__).resolve().parent
def add(out):
    f=out/'index.html'
    a=f.read_text()
    assert 'id="storage12"' not in a
    k='三维分割</h2></div>'
    assert a.count(k)==1
    a=a.replace(k,'''三维分割</h2><button id="storage12" aria-expanded="false" aria-controls="preload12">缓存场景</button></div>
  <div id="preload12" hidden>
   <div id="storageNote12" role="status">提前下载四个模型的高斯数据，切换时复用。以下为总大小，已缓存的包会跳过。照片仍按需加载。</div>
   <progress id="meter12" hidden></progress>
   <button id="local12">当前场景</button><button id="all12">全部八景</button>
   <button id="cancel12" hidden>取消下载</button>
  </div>''')
    f.write_text(a.replace('</body>','<script src="cachetools12.js"></script>\n</body>'))
    shutil.copyfile(C/'cachetools12.js',out/'cachetools12.js')
    with (out/'studio9.css').open('a')as f:
        f.write("""
#storage12{padding:0 9px;height:27px;font-size:12px;color:var(--mint);background:transparent}
#preload12{grid-column:1/-1;font-size:12px;border:1px solid var(--edge);border-radius:10px;background:var(--base);padding:11px;margin-bottom:12px}
#storageNote12{color:var(--quiet);line-height:1.65}
#preload12 button,#preload12 progress{margin-top:8px;width:100%;font-size:12px}
.local #storage12,.local #preload12,#preload12 [hidden]{display:none}
""")
