"""Create a separate, buildable FHGS working copy. No writes to input checkout."""
import os as _sp_os
from pathlib import Path as _sp_Path
_sp_root = _sp_os.getenv('SPIKIVE_ROOT', str(_sp_Path(__file__).resolve().parents[3]))
_sp_project = _sp_os.getenv('SPIKIVE_PROJECT', _sp_root + '/fhgs')
import argparse,difflib,shutil
from pathlib import Path

def make(src,dst):
    dst.mkdir()
    (dst/'libs').mkdir()
    for d in ('core','utils','config','pointcloud'):
        shutil.copytree(src/d,dst/d,ignore=shutil.ignore_patterns('__pycache__'))
    for d in (src/'libs').iterdir():
        if d.name!='non_diff_mechanism':(dst/'libs'/d.name).symlink_to(d.resolve())
    kernel=Path('libs/non_diff_mechanism')
    shutil.copytree(src/kernel,dst/kernel,ignore=shutil.ignore_patterns('__pycache__','*.so','build','*.egg-info','third_party'))
    (dst/kernel/'third_party').symlink_to((src/kernel/'third_party').resolve())
    differences=[]
    def change(path,edits):
        orig=(src/path).read_text()
        text=orig
        for before,after in edits:
            assert text.count(before)==1,(path,before,text.count(before))
            text=text.replace(before,after)
        (dst/path).write_text(text)
        differences.extend(difflib.unified_diff(orig.splitlines(True),text.splitlines(True),'a/'+str(path),'b/'+str(path)))
    change('core/renderer.py',[('render_f_dist = allmap[8:9]', 'render_f_dist = allmap[7:8]  # F_DISTORTION_OFFSET, not accumulated alpha')])
    cuda=kernel/'cuda_rasterizer'
    def stable(text):
        result=[]
        for key in ['float gt_cos_value = dot_norm / (sqrt(sqrt_f_i) * sqrt(sqrt_f_gt));',
                    'float sigmoid = 2.0 / (1.0 + exp(cos_sim_k * (gt_cos_value - cos_sim_lambda)));',
                    'float sigmoid_gt = 2.0 / (1.0 + exp(cos_sim_k * (gt_cos_value - cos_sim_lambda)));']:
            assert key in text
        return [('float gt_cos_value = dot_norm / (sqrt(sqrt_f_i) * sqrt(sqrt_f_gt));',
        '''const bool valid_feature = sqrt_f_i > 1.e-12f && sqrt_f_gt > 1.e-12f;
            const float inv_f = rsqrtf(fmaxf(sqrt_f_i, 1.e-12f));
            const float gt_cos_value = valid_feature ? (dot_norm * inv_f) * rsqrtf(sqrt_f_gt) : 0.f;'''),
        ('float sigmoid = 2.0 / (1.0 + exp(cos_sim_k * (gt_cos_value - cos_sim_lambda)));',
         'const float sigmoid = valid_feature ? 2.f / (1.f + expf(cos_sim_k * (gt_cos_value - cos_sim_lambda))) : 0.f;'),
        ('float sigmoid_gt = 2.0 / (1.0 + exp(cos_sim_k * (gt_cos_value - cos_sim_lambda)));','const float sigmoid_gt = sigmoid;')]
    change(cuda/'forward.cu',stable((src/cuda/'forward.cu').read_text())+[(' / sqrt(sqrt_f_i);',' * inv_f;')])
    change(cuda/'backward.cu',stable((src/cuda/'backward.cu').read_text())+[
        ('float dot_other = 0.0f;','// dot_other is local to the current Gaussian.'),
        ('W_N = dL_depths[WEIGHT_OFFSET  * H * W + pix_id];','W_N = 1.f - T_final;  // recover forward state'),
        ('for (int i = 0; i < NUM_SEMANTIC_CHANNELS; i++)\n\t\t\t\tcollected_semantic_feature[i * BLOCK_SIZE + block.thread_rank()] = semantic_feature[coll_id * NUM_SEMANTIC_CHANNELS + i];','// Read immutable semantics via the tile-local ID below.'),
        ('float f_i = collected_semantic_feature[ch * BLOCK_SIZE + j];','float f_i = semantic_feature[global_id * NUM_SEMANTIC_CHANNELS + ch];'),
        ('float dot_seg = 0.0f;', 'float dot_seg = 0.0f, dot_other = 0.0f;'),
        ('const float f_i = collected_semantic_feature[ch * BLOCK_SIZE + j] / sqrt(sqrt_f_i);','const float f_i = semantic_feature[global_id * NUM_SEMANTIC_CHANNELS + ch] * inv_f;'),
        ('last_fseg += dL_seg_dweight * w;', '''last_fseg += dL_seg_dweight * w;
            // If a caller uses channel 8 independently, sum(w)=1-T_final.
            dL_dalpha += dL_depths[WEIGHT_OFFSET * H * W + pix_id] * T_final / (1.f - alpha);''')])
    change(cuda/'rasterizer_impl.cu',[('float* collected_semantic_feature; \n\tcudaMalloc((void**)&collected_semantic_feature, NUM_SEMANTIC_CHANNELS * BLOCK_SIZE * sizeof(float)); ', '// No grid-wide semantic scratch buffer.'),('collected_semantic_feature), debug)\n\t\tcudaFree(collected_semantic_feature);','nullptr), debug)')])
    (dst/'fhgs.patch').write_text(''.join(differences))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dst',type=Path)
    p.add_argument('--repo',type=Path,default=Path(_sp_project))
    a=p.parse_args()
    make(a.repo.resolve(),a.dst.resolve())
