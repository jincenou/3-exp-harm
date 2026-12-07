"""Create the immutable run contract after successful real-model preflights."""
import platform
import subprocess
from .common import *


def main():
    parity=read_json(RUN/'audit/parity_report.json');benchmark=read_json(RUN/'audit/benchmark.json')
    assert parity['status']=='passed_local_reference_checks' and benchmark['status']=='passed'
    binding=read_json(RUN/'audit/data_binding.json')
    protocol={
        'schema':1,'experiment':'official_zero_shot_quality_timestep_512x288',
        'repository':str(ROOT),'baseline_commit':'e5f6d382c844636f3b4d1cb601c3edfdc0790085',
        'runtime_sources':source_identity(),'weight_identity':read_json(RUN/'audit/weights.json'),
        'records_sha256':binding['records_sha256'],'source_manifests':binding['sources'],
        'timesteps':list(GRID),'size_wh':list(WH),'history':0,'train_updates':0,'seed':42,
        'denoiser_calls_per_image_timestep':1,'dit_calls_per_image_timestep':1,
        'inference':'pinned Cosmos Docker BF16, torch attention, TF32 disabled; encode once then six denoise/decode calls',
        'sigma':'torch.tensor(t, dtype=latent.dtype) / 1000',
        'input_preprocessing':'Pillow 11.1.0 RGB LANCZOS from original image to512x288, FP32 /127.5 -1 then BF16',
        'output_quantization':'FP32 output *0.5 +0.5, clamp[0,1], *255, truncate uint8',
        'scoring_environment':benchmark['scoring_environment'],
        'fid':{'implementation_sha256':sha(ROOT/'harmonizer_eval/fid_inception.py'),'dim':2048,
            'preprocessing':'RGB /255 FP32 ->299 bilinear align_cornersFalse ->2*x-1',
            'covariance':'FP64 unbiased N-1, preserve all repeated record/GT weights'},
        'dino':{'model':'ViT-B/8','key_layer':11,'CLS':True,'distance':'MSE of key cosine self-similarity',
            'resize':'short224 max640','normalization':'ImageNet','references':['camera_gt','composite_input'],
            'aggregation':'record-weighted mean'},
        'crop':{'threshold':128,'bbox_endpoints':'min inclusive,max+1 exclusive','expand_each_side':.15,
            'projection':'floor left/top, ceil right/bottom','primary':'own mask, common-valid members',
            'secondary':'union of both native supports then bbox and expansion, same ROI across qualities'},
        'selection':{'split':'val','separate_A_B':True,'quality':'minimum fullframe FID',
            'common':'minimum equal mean of production and5k FIDs','tie_atol':1e-10,
            'tie_order':['nearest250','lower'],'test_reselection':False},
        'bootstrap':{'unit':'scene','repeats':1000,'seed':20261203,'paired_quality_timesteps_gt':True,
            'seed_groups':{'A_all':0,'B_all':1,'next50_all':2,'A_val':3,'B_val':4,'A_test':5,'B_test':6,'next50_independent':7,'next50_overlap':8},
            'interval':'paired percentiles2.5,97.5','ties':'atol1e-10 split minimum counts evenly'},
        'retention':{'all_predictions_png':False,'all_rgb_sha256':True,'all_features_and_dino':True,
            'visuals':'first new record per worker plus indices divisible by2000','old_outputs':'unchanged'},
        'parity':{'local_report_sha256':sha(RUN/'audit/parity_report.json'),'benchmark_sha256':sha(RUN/'audit/benchmark.json'),
            'peer_original_png_and_feature_parity':'not available; original FID source and weights matched, DINO locally verified'},
    }
    target=RUN/'protocol.json'
    if target.exists():assert read_json(target)==protocol,'Existing protocol cannot be overwritten'
    else:save_json(target,protocol)
    print('PROTOCOL_LOCKED',sha(target),flush=True)


if __name__=='__main__':main()
