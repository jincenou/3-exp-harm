"""Audit exact map identities and produce deterministic GT/map boundary evidence.

No prediction, feature, metric, or main-test-result access. Uses existing metadata
only; visual sheets do not create or revise class labels.
"""
from collections import Counter, defaultdict
import math
import numpy as np
import shapely
from shapely.geometry import Point, box
from shapely.ops import unary_union
from nuscenes.map_expansion.map_api import NuScenesMap
from .common import ROOT, Path, lines, read_json, save_json, sha, image
from .merge_data import write_rows

BASE = Path('/mnt/public_data/nuScenes')
OUT = ROOT / 'runs/scene_type_512x288_20261205/research'
TRUSTED = ('boston-seaport', 'singapore-onenorth')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    source = OUT / 'exposure_context.jsonl'
    audit = read_json(OUT / 'nuscenes_context_audit.json')
    assert sha(source) == audit['exposure_context_sha256']
    data = (ROOT / 'data/driveharm_unified/current').resolve()
    canonical = {r['sample_data_token']: r for r in lines(data / 'metadata/exposures.jsonl')}
    contexts = lines(source)
    maps, polygons, intersections, polygon_arrays = {}, {}, {}, {}
    for location in sorted({r['location'] for r in contexts}):
        m = NuScenesMap(str(BASE), location)
        assert sha(m.json_fname) == audit['source_sha256'][m.json_fname]
        maps[location] = m
        polygons[location] = {r['token']: m.extract_polygon(r['polygon_token']) for r in m.road_segment}
        polygon_arrays[location] = (np.array(list(polygons[location]), dtype=object), np.array(list(polygons[location].values()), dtype=object))
        intersections[location] = unary_union([polygons[location][r['token']] for r in m.road_segment if r['is_intersection']])
    evidence = []
    for row in contexts:
        loc = row['location']; point = Point(*row['xy'])
        # Exhaustive polygon identity check, independent of STRtree membership.
        tokens, shapes = polygon_arrays[loc]
        expected = set(tokens[shapely.contains(shapes, point)])
        assert expected == set(row['map_membership']['road_segment']), row['sample_data_token']
        distance = float(point.distance(intersections[loc].boundary))
        evidence.append({
            'sample_data_token': row['sample_data_token'],
            'location': loc, 'raw_state': row['ego_map_state'],
            'map_qualified': loc in TRUSTED,
            'intersection_boundary_distance_m': distance,
            'within_1m_intersection_boundary': distance <= 1.,
        })
    write_rows(OUT / 'map_boundary_context.jsonl', evidence)
    distances = {r['sample_data_token']: r for r in evidence}
    selected = []
    for loc in TRUSTED:
        for state in ('intersection', 'nonintersection_road'):
            rs = sorted([r for r in contexts if r['location'] == loc and r['ego_map_state'] == state and r['camera'] == 'CAM_FRONT'],
                        key=lambda r: (distances[r['sample_data_token']]['intersection_boundary_distance_m'], r['sample_data_token']))
            for kind, row in [('nearest_boundary', rs[0]), ('median_distance', rs[len(rs)//2]), ('farthest_boundary', rs[-1])]:
                selected.append((kind, row))
    for state in ('intersection', 'unmapped'):
        rs = sorted([r for r in contexts if r['location'] not in TRUSTED and r['ego_map_state'] == state and r['camera'] == 'CAM_FRONT'], key=lambda r: r['timestamp_us'])
        if rs: selected.append(('unqualified_map_example', rs[len(rs)//2]))
    selection = []
    for kind, row in selected:
        c = canonical[row['sample_data_token']]; gt = c['files']['gt']
        selection.append({**row, **distances[row['sample_data_token']], 'selection_reason': kind,
                          'gt_path': str(data / gt['path']), 'gt_sha256': gt['sha256']})
    sheets = []
    for start in range(0, len(selection), 5):
        subset = selection[start:start+5]
        fig, axes = plt.subplots(len(subset), 2, figsize=(14, 3.5*len(subset)), squeeze=False)
        for i, row in enumerate(subset):
            a, b = axes[i]; a.imshow(image(row['gt_path'], row['gt_sha256'])); a.axis('off')
            a.set_title(f"{row['scene']} {row['selection_reason']}\n{row['location']} | {row['raw_state']}", fontsize=10)
            x, y = row['xy']; patch = box(x-35, y-35, x+35, y+35)
            m = maps[row['location']]
            for segment in m.road_segment:
                shape = polygons[row['location']][segment['token']]
                if not shape.intersects(patch): continue
                color = '#ee9999' if segment['is_intersection'] else '#c3c3c3'
                xx, yy = shape.exterior.xy; b.fill(xx, yy, color=color, alpha=.65)
                b.plot(xx, yy, color='#555555', linewidth=.3)
                for ring in shape.interiors:
                    xx, yy = ring.xy; b.fill(xx, yy, color='white')
            b.plot(x, y, 'bo', markersize=5)
            b.set(xlim=(x-35, x+35), ylim=(y-35, y+35), aspect='equal')
            b.set_title(f"ego position | red=intersection flag\nboundary distance={row['intersection_boundary_distance_m']:.3f}m", fontsize=10)
        fig.tight_layout()
        path = OUT / f'map_boundary_review_{start//5:02d}.png'
        fig.savefig(path, dpi=100); plt.close(fig)
        sheets.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
    groups = {}
    for loc in sorted(maps):
        rs = [r for r in evidence if r['location'] == loc]
        groups[loc] = {'exposures': len(rs), 'within_1m': sum(r['within_1m_intersection_boundary'] for r in rs),
                      'distance_min_median_max_m': np.percentile([r['intersection_boundary_distance_m'] for r in rs], [0,50,100]).tolist()}
    result = {'status': 'geometry_audit_passed_visual_review_pending', 'context_sha256': sha(source),
              'code_sha256': sha(__file__), 'exact_exhaustive_polygon_checks': len(evidence),
              'boundary_context_sha256': sha(OUT / 'map_boundary_context.jsonl'),
              'groups': groups, 'selection': selection, 'sheets': sheets,
              'interpretation': 'Distance is to boundary of union of intersection polygons. 1m is a preregistered sensitivity band, not measured map uncertainty. Main membership remains polygon containment; no outcome-dependent deletion.'}
    save_json(OUT / 'map_boundary_audit.json', result)
    print('MAP_BOUNDARY_AUDIT_COMPLETE', len(evidence), groups, flush=True)


if __name__ == '__main__': main()
