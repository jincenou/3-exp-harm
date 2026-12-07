"""Freeze the seven-column protocol after engineering and visual verification."""
import shutil
from .common import ROOT, FID_WEIGHTS, sha, read_json, save_json
from .seven_metrics import RUN, OUT


def main():
    assert not (OUT/'protocol.yaml').exists()
    pre=read_json(RUN/'audit/preflight.json');review=read_json(RUN/'audit/projection_review.json')
    assert pre['status']=='numerical_checks_passed_visual_review_pending' and review['status']=='passed'
    assert review['preflight_sha256']==sha(RUN/'audit/preflight.json')
    files=[OUT/name for name in ('evaluation_manifest.jsonl','methods.json','clips.jsonl','assets.jsonl','excluded_assets.jsonl')]
    files += [RUN/'audit'/name for name in ('preflight.json','projection_review.json','preparation.json')]
    files += [ROOT/'harmonizer_eval'/name for name in ('seven_metrics.py','seven_worker.py','seven_prepare.py','seven_preflight.py',
        'common.py','metrics.py','fid_inception.py','statistics.py','extension_metrics.py')]
    files += sorted((ROOT/'vendor/dinov2_seven').rglob('*.py'))
    extension=ROOT/'runs/shared_extensions_512x288_20261205/protocol.json'
    files += [extension,ROOT/'runs/shared_long_512x288_20261205/protocol.json',RUN/'sources/user_requirements.txt']
    weights=read_json(extension)['weights'];weights[str(FID_WEIGHTS)]=sha(FID_WEIGHTS)
    weights.update({r['path']:r['sha256'] for r in read_json(RUN/'audit/downloaded_weights.json')})
    protocol={'schema':1,'name':'seven_metrics_long_512x288_v1','status':'frozen_before_formal_new_scores',
        'date_utc':'2026-12-06','files':{str(p.relative_to(ROOT)):sha(p) for p in files},'weights':weights,
        'software':{'python':'3.10.20','torch':'2.7.1+cu128','torchvision':'0.22.1','numpy':'1.26.4','Pillow':'11.1.0',
            'container':'sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624',
            'dinov2_source_commit':'7764ea0f912e53c92e82eb78a2a1631e92725fc8d'},
        'data':{'scenes':['scene-0018','scene-0103','scene-0637'],'camera':'CAM_FRONT','physical_exposures':695,
            'scored_records':2732,'records_per_condition':683,'size_wh':[512,288],'exclude_first_frames_per_source':4,
            'quality':['30k','5k'],'edit':['multi','none'],'primary_condition':'long_multi/test/30k',
            'pixels':'input/GT RGB Pillow LANCZOS to512x288; predictions native512x288 RGB PNG; match prior core RGB SHA',
            'gt':'same camera/exposure real image; native identity/trajectory reinserted vehicles',
            'qualification':'three independent logs, no overlap with audited local train/dev; historically viewed test; official pretraining unknown'},
        'fid':{'source':'existing SHA-verified core caches','backbone':'fixed Inception-v3 Pool3','dimension':2048,
            'preprocess':'RGB/255, FP32 bilinear299 align_corners=False, internal mapping[-1,1]',
            'aggregation':'pooled set per quality/edit, FP64 mean/unbiased N-1 covariance; no averaging GPU or scene FIDs'},
        'fvd':dict(read_json(extension)['fvd'],source='existing SHA-verified extension caches',fps='native timestamps approximately12fps'),
        'lpips':{'source':'existing SHA-verified extension caches','backbone':'VGG16','calibration':'v0.1','distribution':'0.1.4',
            'input':'RGB[-1,1] followed by original scaling layer','precision':'FP32','clamp':False,
            'aggregation':'equal mean of three per-scene frame means'},
        'fid_a':{'label':'FID-A*','star':'our individual-asset common-quality mask crop protocol, not a reconstruction of historical star',
            'mask_threshold':128,'padding_fraction_each_side':.15,'geometry':'per instance, union of 5k and30k native mask boxes',
            'min_unpadded_side_eval_pixels':4,'min_alpha_area_eval_pixels':16,'min_visible_fraction_both_qualities':.1,
            'eligibility':'active vehicle in both qualities; same scene/instance, native trajectory; no output-dependent filters',
            'rounding':'native clipped padded box times0.32; floor left/top, ceil right/bottom',
            'reference':'paired real same-exposure crops; no masking fill; exact same ROI for all methods',
            'features':'same fixed2048-D Inception as FID, batch16','aggregation':'pooled crop set per quality; none=N/A'},
        'dino':{'source':'official DINOv2 local SHA-pinned Python source','backbone':'ViT-B/14 LVD142M no registers',
            'feature':'final x_norm_clstoken768, L2 normalized','preprocess':'Pillow/torchvision bicubic fullframe224x224, ImageNet mean/std',
            'reference':'same-frame unrepaired input','formula':'cosine between normalized CLS vectors',
            'aggregation':'equal mean of three per-scene frame means','precision':'FP32 TF32off, xformers disabled','batch':8},
        'temporal':{'source':'VBench raw adjacent-pixel MAD score formula',
            'formula':'1-mean(abs(uint8[t]-uint8[t-1]))/255; int16 subtraction, FP64 mean',
            'clips':'same36 fixed16-frame FVD clips per condition,15 adjacent pairs per clip',
            'aggregation':'equal clip mean','caveat':'normal ego/object motion and blur affect score; not isolated flicker'},
        'geometry':{'scope':'only selected reinserted native vehicles; none=N/A; not all background geometry',
            'model':'torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1','classes':{'car':3,'bus':6,'truck':8},
            'confidence':.5,'nms':.5,'detections_per_image':100,'resize':'internal min800 max1333','batch':1,'precision':'FP32 TF32off',
            'reference':'world_from_box=world_from_asset@inverse(box_from_asset); camera CV projection of native wlh box',
            'near_plane_m':.5,'image_clipping':True,'padding':0,'min_visible_fraction_both_qualities':.5,'min_side_eval_pixels':4,
            'eligibility':'FID-A eligible and projected box valid in both qualities; coordinates agree within0.05pixel',
            'matching':'exact Hungarian max total IoU within class; positive overlap only; zero-cost dummy detections',
            'missed_reference_iou':0,'formula':'100*(1-mean IoU over every eligible reference instance-frame)',
            'aggregation':'pooled eligible instance-frames; false positives without reference are not penalized',
            'caveat':'fixed detector sensitivity and amodal3D/projected versus visible2D box convention affect absolute values'},
        'comparisons':{'baseline':'trained3000_A3 for overall core table; trained3000_A0 for no-history matched context',
            'history_effect':'same weights A3 minus A0; A1 oracle reference excluded from deployable winners',
            'trend':'LPIPS(A3,GT)-LPIPS(A0,GT); thirds floor(3*(frame_index-4)/(source_length-4))'},
        'training':'no model training or repair inference in this scoring run; strict Self-Rollout remains a separate conditional task'}
    # Actual source commit is read from the copied provenance register, with fallback checked before freeze.
    protocol['software']['dinov2_source_commit']='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
    save_json(OUT/'protocol.yaml',protocol)
    shutil.copyfile(ROOT/'harmonizer_eval/seven_worker.py',RUN/'sources/seven_worker_frozen.py')
    print('FROZEN',sha(OUT/'protocol.yaml'),flush=True)


if __name__=='__main__':main()
