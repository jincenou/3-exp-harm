"""Meaningful geometry checks for conservative spatial diagnostic selection."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import region_diagnostics as region
from core import ROOT,sha,save_json

out=ROOT/'cache/region_rule_checks';out.mkdir(parents=True,exist_ok=True)
zero=out/'zero.png';one=out/'one.png';thin=out/'thin.png'
Image.fromarray(np.zeros((900,1600),dtype=np.uint8)).save(zero)
Image.fromarray(np.ones((900,1600),dtype=np.uint8)*255).save(one)
a=np.zeros((900,1600),dtype=np.uint8);a[449,799]=1;Image.fromarray(a).save(thin)
def info(path):
    ref=dict(path=str(path),sha256=sha(path))
    return dict(visible_pair_mask=ref,groups=[dict(masks={k:ref for k in ['native_actor_alpha','unoccluded_asset_alpha','edit_envelope']})])
center=region.clean_tile(info(zero))
assert center==[256,192,512,384]
assert region.clean_tile(info(one)) is None
changed=region.clean_tile(info(thin))
assert changed!=center, 'Single low-intensity source support must not disappear'
asset=[256,192,512,384];clean=region.clean_tile(info(zero),asset)
assert clean is not None
x0,y0,x1,y1=clean
assert max(0,min(x1,asset[2])-max(x0,asset[0]))*max(0,min(y1,asset[3])-max(y0,asset[1]))==0
result=dict(status='passed',empty_support_tile=center,full_support_no_tile=True,thin_source_pixel_changes_tile=changed,
            padded_asset_bbox_excluded=clean,code_sha256=sha(ROOT/'code/region_diagnostics.py'))
save_json(ROOT/'audit/region_rule_checks.json',result);print(json.dumps(result))
