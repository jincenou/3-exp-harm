"""Validation-only diagnostic of the existing, fixed E0/E1 bank. No inference."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path('/mnt/ojc/workplace2/dh_moe_research')
SOURCE = Path('/mnt/ojc/workplace2/dh_scene/reports/analysis/val/final/per_image')
METHODS = ('G_continue', 'E0', 'E1', 'routed', 'mean')
META = ('scene', 'log', 'camera', 'exposure_key', 'source_version', 'roi', 'asset_visible')


def aggregate(rows, values):
    exposures = defaultdict(list)
    identities = {}
    for row, value in zip(rows, values, strict=True):
        key = row['exposure_key']
        identity = (row['scene'], row['log'])
        if key in identities and identities[key] != identity:
            raise ValueError('Exposure spans different scenes/logs')
        identities[key] = identity
        exposures[key].append(value)
    scenes, logs = defaultdict(list), defaultdict(list)
    for key, variants in exposures.items():
        scene, log = identities[key]
        scenes[scene].append(mean(variants))
        logs[log].append(mean(variants))
    per_scene = {key: mean(v) for key, v in sorted(scenes.items())}
    per_log = {key: mean(v) for key, v in sorted(logs.items())}
    return dict(scene_equal=mean(per_scene.values()), log_equal=mean(per_log.values()),
                pair_mean=mean(values), pairs=len(rows), exposures=len(exposures),
                scenes=len(scenes), logs=len(logs), per_scene=per_scene, per_log=per_log)


def main():
    banks, hashes = {}, {}
    for method in METHODS:
        path = SOURCE / (method + '.csv')
        hashes[method] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding='utf-8-sig', newline='') as stream:
            records = list(csv.DictReader(stream))
        banks[method] = {r['pair_id']: r for r in records}
        if len(records) != len(banks[method]):
            raise ValueError('Duplicate pair ID')
    ids = sorted(banks['G_continue'])
    if len(ids) != 2810:
        raise ValueError('Unexpected frozen validation size')
    for method, bank in banks.items():
        if set(bank) != set(ids):
            raise ValueError('Method sample mismatch')
        if any(any(bank[k][f] != banks['G_continue'][k][f] for f in META) for k in ids):
            raise ValueError('Method metadata mismatch: ' + method)
    result = dict(scope='Validation only; GT-selected oracle is not a deployable method',
                  source=str(SOURCE), hashes=hashes,
                  aggregation='Pair oracle, then variant means within exposure, then equal scenes',
                  metrics={})
    diagnostic_rows = []
    for metric in ('lpips', 'asset_lpips'):
        eligible = [k for k in ids if all(banks[m][k][metric] != '' for m in METHODS)]
        rows = [banks['G_continue'][k] for k in eligible]
        scores = {m: [float(banks[m][k][metric]) for k in eligible] for m in METHODS}
        if not all(math.isfinite(v) for vs in scores.values() for v in vs):
            raise ValueError('Nonfinite metric')
        a, b = scores['E0'], scores['E1']
        scores['oracle_E0_E1'] = list(map(min, zip(a, b)))
        summaries = {m: aggregate(rows, vs) for m, vs in scores.items()}
        uniform = summaries['G_continue']['scene_equal']
        ideal = summaries['oracle_E0_E1']['scene_equal']
        routed = summaries['routed']['scene_equal']
        gain = uniform - ideal
        result['metrics'][metric] = dict(
            summaries=summaries, oracle_gain_over_uniform=gain,
            oracle_relative_gain_percent=100 * gain / uniform,
            routing_regret=routed - ideal, actual_routed_gain=uniform - routed,
            identity_residual=(uniform-routed)-(gain-(routed-ideal)),
            E1_wins_pairs=sum(y < x for x, y in zip(a, b)),
            E0_wins_pairs=sum(x < y for x, y in zip(a, b)),
            tie_pairs=sum(x == y for x, y in zip(a, b)),
            oracle_better_logs=sum(summaries['oracle_E0_E1']['per_log'][k] < v
                                   for k, v in summaries['G_continue']['per_log'].items()),
            oracle_better_scenes=sum(summaries['oracle_E0_E1']['per_scene'][k] < v
                                     for k, v in summaries['G_continue']['per_scene'].items()))
        diagnostic_rows.extend(dict(pair_id=k, metric=metric, scene=r['scene'], log=r['log'],
                                    exposure_key=r['exposure_key'], uniform=u, E0=x, E1=y,
                                    oracle=min(x, y), winner='E0' if x < y else 'E1' if y < x else 'tie')
                               for k, r, u, x, y in zip(eligible, rows, scores['G_continue'], a, b))
    if abs(result['metrics']['lpips']['summaries']['G_continue']['scene_equal'] -
           0.2663208421970918) > 1e-12:
        raise ValueError('Aggregation does not reproduce the original uniform result')
    result['interpretation_limits'] = [
        'Asset oracle chooses independently from whole-image oracle; no composited image is evaluated.',
        'Asset metric uses the existing union ROI, not individual assets or contact shadow masks.',
        'Oracle excludes the uniform model from expert choices; it bounds the existing E0/E1 bank only.',
        'FID and FVD cannot be derived from per-image LPIPS selection.',
        'Repeatedly used validation scenes are exploratory, not fresh confirmatory data.']
    (ROOT / 'audit/oracle.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    with (ROOT / 'audit/oracle_pairs.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)
    print(json.dumps({m: {k:v for k,v in r.items() if k != 'summaries'}
                      for m,r in result['metrics'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
