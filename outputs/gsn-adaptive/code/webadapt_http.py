"""Verify an exported public directory privately over a loopback HTTP server."""
from argparse import ArgumentParser
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
from threading import Thread
import os,sys,subprocess

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass

def main(root,shots):
    root=root.resolve()
    for p in ['index.html','catalog.js','data','scene.js','temporal.js']:
        if not (root/p).exists():raise FileNotFoundError(root/p)
    with ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=root)) as app:
        thread=Thread(target=app.serve_forever,daemon=True)
        thread.start()
        try:
            url=f'http://127.0.0.1:{app.server_address[1]}/index.html'
            for name in ['webadapt_check.cjs','webadapt_ui.cjs']:
                extra=[shots] if name.endswith('_ui.cjs') and shots else []
                subprocess.run(['node',Path(__file__).with_name(name),url,*extra],
                    env={**os.environ,'PYTHON':sys.executable,'CUDA_VISIBLE_DEVICES':''},check=True)
        finally:
            app.shutdown()
            thread.join()

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('viewer',type=Path)
    p.add_argument('--shots',type=Path)
    a=p.parse_args()
    main(a.viewer,a.shots)
