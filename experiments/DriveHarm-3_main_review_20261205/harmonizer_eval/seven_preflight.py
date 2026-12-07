"""Numerical and projection checks before freezing or viewing comparative scores."""
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from .common import ROOT, sha, lines, read_json, save_json
from .seven_metrics import RUN, OUT, DINO, DETECTOR, Dino, Detector, configure, match, temporal, iou_matrix, projected_box, linear_sum_assignment
from .seven_worker import pixels
from .metrics import Metrics


def main():
    configure(); rows=lines(OUT/'evaluation_manifest.jsonl'); assets=lines(OUT/'assets.jsonl')
    from itertools import permutations
    rng=np.random.default_rng(42)
    for n,m in ((2,4),(4,2),(4,4)):
        for _ in range(10):
            cost=-rng.uniform(size=(n,m));ri,di=linear_sum_assignment(cost)
            pad=np.pad(cost,((0,0),(0,max(0,n-m))))
            expected=min(sum(pad[i,j] for i,j in enumerate(cols)) for cols in permutations(range(pad.shape[1]),n))
            assert abs(float(cost[ri,di].sum())-expected)<1e-12
    # Closed-form matching exercises one-to-one conflicts, wrong classes, and misses.
    ref=[{'label':3,'geometry_box':[0,0,10,10]},{'label':3,'geometry_box':[20,0,30,10]},
         {'label':8,'geometry_box':[40,0,50,10]}]
    pred=[{'label':3,'box':[0,0,10,10]},{'label':8,'box':[20,0,30,10]}]
    v,m=match(ref,pred);np.testing.assert_equal(v,[1.,0.,0.]);np.testing.assert_equal(m,[0,-1,-1])
    duplicate,_=match(ref[:1]*2,pred[:1]);np.testing.assert_equal(sorted(duplicate),[0,1])
    black=np.zeros((16,8,8,3),np.uint8); assert temporal(black)==1
    ramp=np.broadcast_to(np.arange(16,dtype=np.uint8)[:,None,None,None],black.shape)
    assert abs(temporal(ramp)-(1-1/255))<1e-15
    # Analytic pinhole cube verifies coordinate conversion and edge near clipping.
    cam={'K':[[100,0,800],[0,100,450],[0,0,1]],'model_camera_to_world':[[1,0,0,0],[0,-1,0,0],[0,0,-1,0]],'train_from_world':np.eye(4).tolist()}
    pose=np.eye(4);pose[2,3]=10
    fake={'camera_metadata':cam,'world_transforms':{'x':pose.tolist()},'width':1600,'height':900,
          'asset_bindings':{'x':{'box_from_asset':np.eye(4).tolist(),'native_dimensions_wlh':[2,2,2]}}}
    expected=np.array([800-100/9,450-100/9,800+100/9,450+100/9])*.32
    np.testing.assert_allclose(projected_box(fake,'x'),expected,atol=1e-12)
    selected=[]
    for scene in sorted({r['scene'] for r in rows}):
        choices=[a for a in assets if a['scene']==scene and a['quality']=='30k' and a['geometry_valid']]
        selected.append(max(choices,key=lambda a:(a['geometry_box'][2]-a['geometry_box'][0])*(a['geometry_box'][3]-a['geometry_box'][1])))
    pictures=[pixels(rows[a['row_index']],'GT') for a in selected]
    start=time.monotonic();model=Dino(); batch=model(pictures); single=np.concatenate([model([p]) for p in pictures]); repeat=model(pictures)
    np.testing.assert_allclose(batch,single,atol=3e-6,rtol=3e-5);np.testing.assert_array_equal(batch,repeat)
    selfcos=(batch.astype(np.float64)**2).sum(1);np.testing.assert_allclose(selfcos,1,atol=2e-6)
    dino_seconds=time.monotonic()-start;del model;torch.cuda.empty_cache()
    model=Detector();detected=[model([p])[0] for p in pictures];again=[model([p])[0] for p in pictures]
    assert detected==again
    detector_info=[]
    for a,p,ds in zip(selected,pictures,detected):
        ious,_=match([a],ds);detector_info.append({'asset_id':a['id'],'gt_detection_iou':float(ious[0]),'detections':ds})
        native=Image.new('RGB',(1024,340),'white');native.paste(p.resize((1024,576)).crop((0,160,1024,480)),(0,20))
        # Separate full-frame overlays, no crop coordinates hidden from the reviewer.
        overlay=p.resize((1024,576));draw=ImageDraw.Draw(overlay);b=np.array(a['geometry_box'])*2
        draw.rectangle(b.tolist(),outline='red',width=3)
        for d in ds:
            if d['label']==a['label']:draw.rectangle((np.array(d['box'])*2).tolist(),outline='lime',width=2)
        overlay.save(RUN/'audit'/f"projection_{a['scene']}.png")
    del model;torch.cuda.empty_cache()
    fid=Metrics(dino=False);crops=[p.crop(a['crop']) for p,a in zip(pictures,selected)]
    batched=fid.features(crops);singles=np.concatenate([fid.features([p]) for p in crops])
    np.testing.assert_allclose(batched,singles,atol=2e-5,rtol=2e-4)
    save_json(RUN/'audit/preflight.json',{'status':'numerical_checks_passed_visual_review_pending','matching_and_missing':True,'hungarian_vs_bruteforce':True,
        'temporal_constant_and_ramp':True,'pinhole_projection_analytic':True,'dino_max_batch_abs':float(np.max(np.abs(batch-single))),
        'dino_repeat_exact':True,'dino_self_cosine':selfcos.tolist(),'dino_probe_seconds':dino_seconds,'detector_repeat_exact':True,
        'fid_max_batch_abs':float(np.max(np.abs(batched-singles))),'geometry_gt_probes':detector_info,
        'weights':{str(p):sha(p) for p in (DINO,DETECTOR)},'manifest_sha256':sha(OUT/'evaluation_manifest.jsonl'),
        'assets_sha256':sha(OUT/'assets.jsonl')})
    print('PREFLIGHT_NUMERICS_PASSED',flush=True)


if __name__=='__main__':main()
