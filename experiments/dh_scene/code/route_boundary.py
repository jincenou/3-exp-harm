"""Choose train/development inputs nearest the frozen centroid decision boundary."""
import json
import argparse
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/ojc/workplace2/dh_scene')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--router',default=str(ROOT/'features/selection/router.npz'))
    parser.add_argument('--features',default=str(ROOT/'features/daclip'))
    parser.add_argument('--output',default=str(ROOT/'data/route_boundary_witness.jsonl'))
    args=parser.parse_args()
    with np.load(args.router,allow_pickle=False) as params:
        mean,scale,components,centers=(params[k] for k in ('mean','scale','components','centers'))
    margins={}
    for path in sorted(Path(args.features).glob('shard_*/chunk_*.npz')):
        with np.load(path,allow_pickle=False) as data:
            projected=((data['features']-mean)/scale)@components.T
            distances=((projected[:,None]-centers[None])**2).sum(-1)
            sorted_distance=np.sort(distances,axis=1)
            for identity,distance in zip(data['ids'].tolist(),sorted_distance):
                margins[identity]=float(distance[1]-distance[0])
    selected=[]
    for split in ('train','val'):
        rows=list(map(json.loads,(ROOT/f'data/{split}.jsonl').read_text().splitlines()))
        ordered=sorted(rows,key=lambda row:(margins[row['id']],row['id']))[:8]
        selected.extend([dict(row,engineering_split=split,route_margin_squared_distance=margins[row['id']]) for row in ordered])
    destination=Path(args.output)
    destination.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in selected))
    print(json.dumps({'rows':len(selected),'minimum_margin':min(margins[r['id']] for r in selected),'test_used':False}))

if __name__=='__main__':main()
