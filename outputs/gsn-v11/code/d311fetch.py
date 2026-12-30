"""Retrieve only a pinned public timm safetensors model. No remote code."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'gsn-v10/code'))
import native10_fetch as fetch
D=Path(os.getenv('D311','/dev/shm/gsn11/dino11'))
variants={
 'Hplus':(('timm/vit_huge_plus_patch16_dinov3.lvd1689m','dd0addc09788111fa893d24799a44744ba022eee'),'model.safetensors',3362084520,'0d54131c846c91a78ec7641482f32e45b27cb4895f83653c038f305f18c7e61c'),
 'L':(('timm/vit_large_patch16_dinov3.lvd1689m','30c1109559f65dea34316b0d4842d35c5771fe11'),'model.safetensors',1212347640,'45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941')
}
def cached(name):
    repo,file,n,sha=variants[name]
    return Path.home()/'.cache/GaussianNeurons/image_family'/repo[0].split('/')[1]/file
if __name__=='__main__':
    name=sys.argv[1]if len(sys.argv)>1 else 'Hplus'
    assert name in variants
    if cached(name).exists():
        assert fetch.digest(cached(name))==variants[name][3]
        print('verified cached model',cached(name))
        sys.exit(0)
    fetch.D=D
    fetch.weights[name]=variants[name]
    fetch.main(name)
