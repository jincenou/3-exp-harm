"""Plot exact stored RGB predictions for explicitly selected diagnostic cases."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from harmonizer_eval.common import image, lines, read_json, save_json, sha


def main():
    root = Path('runs/scene_20261206')
    out = root / 'reports/visuals/cases'
    out.mkdir(parents=True, exist_ok=True)
    cases = read_json(root / 'reports/shared_visual_candidates.json')['cases']
    rows = {r['id']: r for r in lines(root / 'shared/predicted/scoring_manifest.jsonl')}
    selected = [c for c in cases if c['group'] == 'long_multi/test/30k'
                or (c['group'] == 'long_multi/test/5k' and c['scene'] == 'scene-0637')]
    result = []
    for c in selected:
        row = rows[c['record_id']]
        pictures = [image(row['paths']['input'], row['sha256']['input']),
                    image(row['paths']['gt'], row['sha256']['gt'])]
        labels = ['Input', 'Real GT']
        sources = []
        for method in ['uniform8', 'uniform16', 'E0', 'E1']:
            prediction = read_json(root / f"shared/{method}/records/{row['id']}.json")
            path = Path(prediction['prediction_path'])
            if sha(path) != prediction['prediction_sha256']:
                raise RuntimeError('Stored pixels changed')
            with Image.open(path) as picture:
                pictures.append(picture.copy())
            labels.append(method + (' [selected]' if method == row['selected_method'] else ''))
            sources.append({'method': method, 'path': str(path), 'sha256': sha(path)})
        fig, axes = plt.subplots(2, 3, figsize=(12, 5), dpi=150)
        for axis, picture, label in zip(axes.flat, pictures, labels):
            axis.imshow(picture); axis.set_title(label); axis.axis('off')
        fig.suptitle(f"{row['scene']} {row['quality']} frame {row['frame_index']}: route - U8 LPIPS = {c['delta_lpips']:+.5f}")
        fig.tight_layout()
        target = out / f"{row['scene']}_{row['quality']}_{c['selection']}.png"
        fig.savefig(target); plt.close(fig)
        result.append(dict(c, route=row['selected_method'], figure=str(target),
                           figure_sha256=sha(target), prediction_sources=sources))
    save_json(root / 'reports/diagnostic_visual_samples.json', result)
    print('DIAGNOSTIC_VISUALS_SAVED', len(result), flush=True)


if __name__ == '__main__':
    main()
