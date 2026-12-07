#!/usr/bin/env python3
"""Fixed middle/last exposure contact sheets; no outcome-dependent selection."""
import argparse
import json
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont

from history_protocol import atomic_json,read_groups,sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();groups=read_groups(a.manifest);a.output.mkdir(parents=True,exist_ok=True)
    planned=[]
    for key,rows in sorted(groups.items()):
        if key[2]!='multi':
            continue
        for label,position in [('middle',len(rows)//2),('last',len(rows)-1)]:
            planned.append({'key':list(key),'sample':label,'position':position,'frame_index':rows[position]['frame_index'],
                'sample_data_token':rows[position]['sample_data_token'],'timestamp_us':rows[position]['timestamp_us'],
                'research_split':rows[position]['research_split'],'scene':rows[position]['scene']})
    plan={'selection_rule':'For every sequence and both reconstruction stages, multi only: floor(N/2), N-1; fixed before visual inspection',
        'manifest_sha256':sha256_file(a.manifest),'samples':planned}
    plan_path=a.output/'fixed_selection.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Fixed qualitative selection changed')
    atomic_json(plan_path,plan)
    try:
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    except OSError:
        font=ImageFont.load_default(size=20)
    result=[]
    for sample in planned:
        key=tuple(sample['key']);rows=groups[key];row=rows[sample['position']]
        source=[('input',Path(row['paths']['input']),row.get('file_sha256',{}).get('input')),
                ('GT',Path(row['paths']['gt']),row.get('file_sha256',{}).get('gt'))]
        missing=[];protocols=set();models=set()
        for branch in ['A0','A1','A2','A3']:
            directory=a.predictions/key[0]/f'step{key[1]}'/key[2]/branch
            log=directory/'predictions.jsonl'
            if not log.exists():
                missing.append(branch);continue
            records=[json.loads(line) for line in log.read_text().splitlines() if line.strip()]
            selected=[r for r in records if r['frame_index']==row['frame_index']]
            if not selected:
                missing.append(branch);continue
            if len(selected)!=1:
                raise ValueError('Duplicate selected physical exposure')
            record=selected[0];header=json.loads((directory/'run.json').read_text())
            if header['manifest_sha256']!=plan['manifest_sha256']:
                raise ValueError('Contact sheet manifest differs from inference')
            for field in ['sequence_id','frame_index','sample_data_token','timestamp_us','reconstruction_step','edit_mode']:
                if record[field]!=row[field]:
                    raise ValueError(f'Contact sheet exposure mismatch: {branch}/{field}')
            if record['protocol_sha256']!=header['protocol_sha256']:
                raise ValueError('Contact sheet protocol mismatch')
            protocols.add(record['protocol_sha256']);models.add(header['model_sha256'])
            path=Path(record['output_path'])
            if path.resolve()!=(directory/f'{row["frame_index"]:06d}.png').resolve():
                raise ValueError('Contact sheet source outside its branch')
            source.append((branch,path,record['output_sha256']))
        if missing:
            result.append({**sample,'status':'pending','missing_branches':missing});continue
        if len(protocols)!=1 or len(models)!=1:
            raise ValueError('Contact sheet mixes protocols or model checkpoints')
        destination=a.output/f'{row["scene"]}_step{key[1]}_{sample["sample"]}.png'
        canvas=Image.new('RGB',(1920,856),(16,19,25));draw=ImageDraw.Draw(canvas);sources=[]
        for j,(label,path,expected) in enumerate(source):
            actual=sha256_file(path)
            if expected and actual!=expected:
                raise ValueError(f'Contact sheet source changed: {path}')
            x,y=(j%3)*640,(j//3)*392
            with Image.open(path) as image:
                canvas.paste(image.convert('RGB').resize((640,360),Image.Resampling.BILINEAR),(x,y+30))
            draw.text((x+8,y+3),label,font=font,fill='white')
            sources.append({'panel':label,'path':str(path),'sha256':actual})
        elapsed=(row['timestamp_us']-rows[0]['timestamp_us'])/1e6
        draw.text((8,790),f"{row['research_split']} | {row['scene']} | step{key[1]} multi | fixed {sample['sample']} frame {row['frame_index']} | t={elapsed:.3f}s",font=font,fill='white')
        draw.text((8,820),'Fixed middle/last physical exposures from every sequence; no sample selected by visual quality.',font=font,fill=(235,215,140))
        canvas.save(destination)
        result.append({**sample,'status':'complete','file':str(destination.resolve()),'sha256':sha256_file(destination),
            'protocol_sha256':next(iter(protocols)),'model_sha256':next(iter(models)),'sources':sources})
    atomic_json(a.output/'receipt.json',{'complete':all(r['status']=='complete' for r in result),
        'planned_samples':len(planned),'completed_samples':sum(r['status']=='complete' for r in result),
        'selection_sha256':sha256_file(plan_path),'samples':result,'script_sha256':sha256_file(__file__)})
    print(json.dumps({'planned':len(planned),'complete':sum(r['status']=='complete' for r in result)},ensure_ascii=False))


if __name__=='__main__':
    main()
