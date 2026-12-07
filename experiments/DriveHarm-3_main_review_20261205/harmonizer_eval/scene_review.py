"""Create score-independent scene evidence sheets from the canonical real GTs."""
from collections import defaultdict
import textwrap
from .common import ROOT, Path, sha, lines, read_json, save_json, image


def main():
    from PIL import Image, ImageDraw, ImageFont
    data=(ROOT/'data/driveharm_unified/current').resolve()
    assert read_json(data/'NAMESPACE_VERIFICATION.json')['status']=='passed'
    output=ROOT/'runs/scene_type_512x288_20261205';output.mkdir(parents=True,exist_ok=True)
    rows=lines(data/'metadata/exposures.jsonl');groups=defaultdict(dict)
    for r in rows:groups[r['scene']][r['sample_data_token']]=r
    official=Path('/mnt/public_data/nuScenes/v1.0-trainval/scene.json')
    meta={r['name']:r for r in read_json(official)}
    selection=[]
    for scene,by_token in sorted(groups.items()):
        cameras=defaultdict(list)
        for r in by_token.values():cameras[r['camera']].append(r)
        for rs in cameras.values():rs.sort(key=lambda r:r['timestamp_us'])
        front=cameras['CAM_FRONT'];back=cameras['CAM_BACK'];assert front and back
        chosen=[('front_start',front[0]),('front_mid',front[len(front)//2]),('front_end',front[-1]),('back_mid',back[len(back)//2])]
        selection.append({'scene':scene,'log_token':meta[scene]['log_token'],'description':meta[scene]['description'],
            'examples':[{'view':view,'id':r['id'],'sample_data_token':r['sample_data_token'],'camera':r['camera'],
                'timestamp_us':r['timestamp_us'],'path':str(data/r['files']['gt']['path']),'sha256':r['files']['gt']['sha256']} for view,r in chosen]})
    save_json(output/'review_selection.json',{'status':'evidence_selection_only','dataset_release_sha256':sha(data/'RELEASE.json'),
        'scene_metadata_sha256':sha(official),'rule':'All 51 scenes; first/middle/last front GT and middle back GT by timestamp. No metric/prediction access.',
        'source_code_sha256':sha(Path(__file__)),'scenes':selection})
    font_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font=ImageFont.truetype(str(font_path),14) if font_path.is_file() else ImageFont.load_default(size=14)
    for start in range(0,len(selection),8):
        page=selection[start:start+8];canvas=Image.new('RGB',(1280,230*len(page)),(245,245,245));draw=ImageDraw.Draw(canvas)
        for i,scene in enumerate(page):
            text=scene['scene']+' | '+scene['description']
            for j,line in enumerate(textwrap.wrap(text,155)[:2]):draw.text((8,i*230+2+j*17),line,font=font,fill='black')
            for column,ex in enumerate(scene['examples']):
                picture=image(ex['path'],ex['sha256']).resize((320,180),Image.Resampling.LANCZOS)
                canvas.paste(picture,(column*320,i*230+47))
                draw.text((column*320+5,i*230+30),ex['view'],font=font,fill='black')
        filename=output/f'scene_evidence_{start//8:02d}.jpg';canvas.save(filename,quality=92)
        print('SCENE_REVIEW_SHEET',filename,flush=True)


if __name__=='__main__':main()
