"""Regenerate requested lossless predictions and verify recorded RGB hashes."""
import argparse
import hashlib
from datetime import datetime,timezone
import numpy as np
import torch
from .common import *
from .runtime import SingleStepHarmonizer


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--key');g.add_argument('--fixed-gallery',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    protocol=read_json(RUN/'protocol.json');assert protocol['runtime_sources']==source_identity()
    rows=lines(RUN/'manifests/records.jsonl')
    if a.fixed_gallery:
        ids={r['id'].rsplit('__',1)[0] for r in read_json(RUN/'audit/parity_report.json')['results']}
        selected=[r for r in rows if r['key'] in ids]
    else:selected=[r for r in rows if r['key']==a.key]
    assert selected,'No matching key';wanted={r['index'] for r in selected};expected={}
    for path in (RUN/'features').glob('*/*.npz'):
        with np.load(path,allow_pickle=False) as f:
            indices=f['indices'];overlap=wanted.intersection(indices.tolist())
            if overlap:
                note=read_json(path.with_suffix('.json'))
                assert sha(path)==note['sha256'] and note['protocol_sha256']==sha(RUN/'protocol.json')
                hashes=f['rgb_sha256']
                for j,index in enumerate(indices):
                    if index in overlap:expected[int(index)]=list(hashes[j])
    assert set(expected)==wanted,'Requested records must have completed formal feature blocks'
    runner=SingleStepHarmonizer();results=[]
    for row in selected:
        src=image(row['paths']['input'],row['sha256']['input']);gt=image(row['paths']['gt'],row['sha256']['gt'])
        pred,events=runner.predict(src);pictures=[gt,src,*pred]
        actual=[hashlib.sha256(np.asarray(p).tobytes()).hexdigest() for p in pictures]
        assert actual==expected[row['index']],f'Replay differs from formal RGB: {row["id"]}'
        dest=RUN/'visuals'/row['id'];dest.mkdir(exist_ok=True)
        for name,picture in zip(['gt','input',*(f't{t}' for t in GRID)],pictures):
            path=dest/(name+'.png')
            if path.exists():assert np.array_equal(np.asarray(image(path,resize=False)),np.asarray(picture))
            else:picture.save(path)
        results.append({'id':row['id'],'rgb_sha256':actual,'formal_rgb_verified':True,'events':events})
        print('REPLAY_VERIFIED',row['id'],flush=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    save_json(RUN/'audit'/f'replay_{stamp}.json',{'protocol_sha256':sha(RUN/'protocol.json'),
        'additional_dit_calls':len(results)*6,'selection':'preflight sample keys and paired qualities' if a.fixed_gallery else a.key,'results':results})


if __name__=='__main__':main()
