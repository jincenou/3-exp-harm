#!/usr/bin/env python3
"""Plot only a complete, source-verified real five-timestep analysis.

Requires matplotlib in the execution environment. Imports plotting dependencies
only after validating the real report. No synthetic data or default scores.
Run --validate-only for a stdlib preflight. Missing/incomplete input is an error.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID = (100, 175, 250, 350, 400)
GROUPS = (('A', 'production'), ('A', '5k'), ('B', 'production'), ('B', '5k'), ('next50', 'production'))
MAIN_CATEGORIES = ('all', 'night', 'rain', 'rain_without_night_mention',
                   'intersection', 'parking', 'construction', 'congestion')
NEXT_CATEGORIES = ('all', 'intersection', 'parking', 'construction')
TYPE_CATEGORIES = tuple(c for c in MAIN_CATEGORIES if c != 'all')
TAGS = ('night', 'rain', 'intersection', 'parking', 'construction', 'congestion')
LABELS = {'all': 'All scenes', 'night': 'Night mentioned', 'rain': 'Rain mentioned',
          'rain_without_night_mention': 'Rain, no night mention', 'intersection': 'Intersection',
          'parking': 'Parking', 'construction': 'Construction', 'congestion': 'Congestion'}
TAG_LABELS = ('Night', 'Rain', 'Junction', 'Parking', 'Constr.', 'Traffic')
COLORS = {('A', 'production'): '#0072B2', ('A', '5k'): '#0072B2',
          ('B', 'production'): '#D55E00', ('B', '5k'): '#D55E00', ('next50', 'production'): '#7B4DA8'}
TAU_COLORS = ('#E0F3F8', '#ABD9E9', '#74ADD1', '#4575B4', '#313695')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f'{label}: finite numeric value required')
    return float(value)


def curve(item, tau, metric='lpips'):
    return finite(item['curves'][str(tau)][metric], f'{item.get("scene", item.get("category"))}/{tau}/{metric}')


def validate(report_path, protocol_path):
    if not report_path.is_file():
        raise FileNotFoundError(f'Complete real report required; not found: {report_path}')
    if not protocol_path.is_file():
        raise FileNotFoundError(f'Locked protocol required; not found: {protocol_path}')
    report = json.loads(report_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    if report.get('status') != 'complete':
        raise ValueError('Report is not complete')
    if tuple(report.get('grid', ())) != GRID or tuple(protocol.get('grid', ())) != GRID:
        raise ValueError('Expected the locked five-point grid including a real 400 result')
    coverage = report.get('coverage', {})
    expected_jobs = protocol.get('expected_new_predictions')
    if type(expected_jobs) is not int or expected_jobs <= 0:
        raise ValueError('Locked protocol does not declare expected prediction jobs')
    if coverage.get('n_jobs') != expected_jobs or coverage.get('n_rows') != expected_jobs * len(GRID):
        raise ValueError('Real analysis coverage does not match the locked full population')
    sources = report.get('sources', {})
    for name in ('table', 'official_scenes'):
        source = sources.get(name, {})
        p = Path(source.get('path', ''))
        if not p.is_file() or sha(p) != source.get('sha256'):
            raise ValueError(f'Missing or changed real source: {name}')
    if sources['official_scenes']['sha256'] != protocol['official_scene_source']['sha256']:
        raise ValueError('Official scene source differs from the locked protocol')
    if report.get('selection_metric') != 'lpips':
        raise ValueError('This plot expects primary LPIPS selection')
    summaries = {}
    for s in report.get('summaries', []):
        key = (s['experiment'], s['version'], s['category'])
        if key in summaries:
            raise ValueError(f'Duplicate summary {key}')
        summaries[key] = s
        if set(map(int, s['curves'])) != set(GRID):
            raise ValueError(f'Incomplete type curve {key}')
        for t in GRID:
            for metric in ('lpips', 'psnr', 'ssim'):
                curve(s, t, metric)
        if s['best_tau'] not in GRID or s['n_scenes'] != len(s['scenes']) or s['n_logs'] != len(s['logs']):
            raise ValueError(f'Invalid type support/best tau {key}')
        cv = s['cross_validation']
        if cv['minimum_other_logs_for_tag_selection'] != 2:
            raise ValueError('Type donor threshold changed')
        eligible = cv['eligible_tag_scenes_only']
        if (eligible is None) != (cv['n_tag_eligible_scenes'] == 0):
            raise ValueError(f'Unsupported/evaluable status mismatch {key}')
        for f in cv['folds']:
            if f['status'] == 'complete' and not f['fallback'] and f['n_tag_train_logs'] < 2:
                raise ValueError(f'Insufficient tag donor logs used as a rule: {key}')
    for exp, version in GROUPS:
        if (exp, version, 'all') not in summaries:
            raise ValueError(f'Missing full dataset/version summary {exp}/{version}')
    per_scene = {}
    for s in report.get('per_scene', []):
        key = (s['experiment'], s['version'], s['scene'])
        if key in per_scene:
            raise ValueError(f'Duplicate scene/version {key}')
        per_scene[key] = s
        if set(map(int, s['curves'])) != set(GRID) or s['best_tau'] not in GRID:
            raise ValueError(f'Incomplete per-scene result {key}')
        if not s['near_optimal_tau'] or any(t not in GRID for t in s['near_optimal_tau']):
            raise ValueError(f'Invalid near-optimal set {key}')
        for tau in GRID:
            curve(s, tau)
    for exp, version in GROUPS:
        actual = {scene for e, v, scene in per_scene if (e, v) == (exp, version)}
        expected = set(summaries[(exp, version, 'all')]['scenes'])
        if actual != expected:
            raise ValueError(f'Scene/type coverage mismatch {exp}/{version}')
    if len(per_scene) != coverage['n_scene_version_units']:
        raise ValueError('Per-scene unit count mismatch')
    return report, summaries, per_scene, {'report': {'path': str(report_path.resolve()), 'sha256': sha(report_path)},
                                         'protocol': {'path': str(protocol_path.resolve()), 'sha256': sha(protocol_path)},
                                         'table_sha256': sources['table']['sha256']}


def short_group(exp, version):
    return f'{"Next50" if exp == "next50" else exp} {"prod" if version == "production" else version}'


def support(s):
    return f'{s["n_scenes"]} scenes / {s["n_logs"]} logs'


def limits(values, minimum_span=.002, symmetric=False):
    values = [finite(v, 'axis value') for v in values]
    lo, hi = min([0.] + values), max([0.] + values)
    if symmetric:
        bound = max(abs(lo), abs(hi), minimum_span / 2) * 1.18
        return -bound, bound
    span = max(hi - lo, minimum_span)
    # Zero is always visible; no truncated zero-relative LPIPS axes.
    return min(lo - span * .1, -minimum_span * .1), max(hi + span * .1, minimum_span * .1)


def save(fig, stem, out, plt):
    results = []
    for extension in ('png', 'pdf'):
        path = out / f'{stem}.{extension}'
        kwargs = {'facecolor': 'white'}
        if extension == 'png':
            kwargs['dpi'] = 180
        else:
            kwargs['metadata'] = {'Title': stem, 'Creator': 'Source-verified DH scene/timestep analysis'}
        fig.savefig(path, **kwargs)
        results.append({'path': str(path), 'sha256': sha(path)})
    plt.close(fig)
    return results


def plot_type_curves(summary, out, plt, ticker):
    fig, axes = plt.subplots(3, 4, figsize=(17.4, 11.5))
    fig.subplots_adjust(left=.065, right=.985, bottom=.105, top=.855, hspace=.57, wspace=.29)
    panels = [('Main34', category) for category in MAIN_CATEGORIES] + [('Next50', category) for category in NEXT_CATEGORIES]
    handles = {}
    for ax, (dataset_label, category) in zip(axes.flat, panels):
        groups = GROUPS[:4] if dataset_label == 'Main34' else GROUPS[4:]
        values, available = [], []
        for exp, version in groups:
            s = summary.get((exp, version, category))
            if s is None:
                continue
            delta = [curve(s, t) - curve(s, 250) for t in GRID]
            values.extend(delta); available.append((exp, version, s))
            line, = ax.plot(GRID, delta, color=COLORS[(exp, version)],
                            linestyle='--' if version == '5k' else '-',
                            marker='s' if version == '5k' else 'o', markersize=4, linewidth=1.6,
                            label=short_group(exp, version))
            handles[(exp, version)] = line
        if not available:
            ax.text(.5, .5, 'NA: no tagged scenes', transform=ax.transAxes, ha='center', va='center')
        elif dataset_label == 'Main34':
            a = next((s for exp, _, s in available if exp == 'A'), None)
            b = next((s for exp, _, s in available if exp == 'B'), None)
            counts = 'A/B: ' + support(a) if a and b and (a['n_scenes'], a['n_logs']) == (b['n_scenes'], b['n_logs']) else '; '.join(f'{e}: {support(s)}' for e, v, s in available if v == 'production')
            ax.set_title(f'Main34 | {LABELS[category]}\n{counts}', fontsize=10, pad=8)
        else:
            ax.set_title(f'Next50 | {LABELS[category]}\n{support(available[0][2])}', fontsize=10, pad=8)
        ax.axhline(0, color='#505050', linewidth=.8, zorder=0)
        ax.set_xlim(90, 410); ax.set_xticks(GRID); ax.tick_params(labelsize=8)
        ax.set_ylim(*limits(values))
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f' if span < .025 else '%.3f'))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
        ax.set_xlabel('Timestep', fontsize=9); ax.set_ylabel('Delta LPIPS', fontsize=9)
        ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Scene-type timestep curves', x=.5, y=.975, fontsize=17, weight='bold')
    fig.text(.5, .942, 'Delta LPIPS = L(tau) - L(250). Negative is better. Scene-equal means; panel y-scales differ.', ha='center', fontsize=11)
    fig.legend([handles[g] for g in GROUPS if g in handles], [short_group(*g) for g in GROUPS if g in handles],
               loc='upper center', bbox_to_anchor=(.5, .925), ncol=5, frameon=False, fontsize=10)
    fig.text(.065, .048, 'A: unedited reconstruction. B: both-visible edits. A/B exposure pools differ; their overall difference is not an editing effect.', fontsize=9)
    fig.text(.065, .027, 'Labels overlap and come from official descriptions; no night mention does not establish daytime. Next50 is an internal analysis.', fontsize=9)
    return save(fig, '01_type_delta_lpips', out, plt)


def plot_scene_heatmap(report, per_scene, out, plt, colors, patches):
    main_scenes = sorted({scene for exp, _, scene in per_scene if exp in ('A', 'B')})
    next_scenes = sorted({scene for exp, _, scene in per_scene if exp == 'next50'})
    # Each physical named scene is one row per inventory; tags never duplicate rows.
    fig = plt.figure(figsize=(14.3, 12.8))
    gs = fig.add_gridspec(1, 5, width_ratios=(4, 3.15, .85, 1.1, 3.15),
                          left=.09, right=.985, bottom=.13, top=.84, wspace=.13)
    main_ax, main_tag_ax, next_ax, next_tag_ax = [fig.add_subplot(gs[0, i]) for i in (0, 1, 3, 4)]
    cmap = colors.ListedColormap(TAU_COLORS); cmap.set_bad('#F4F4F4')
    norm = colors.BoundaryNorm([i - .5 for i in range(len(GRID) + 1)], cmap.N)

    def draw(ax, tagax, names, groups, title):
        matrix, annotations = [], []
        tag_rows = []
        for scene in names:
            vals, texts, records = [], [], []
            for exp, version in groups:
                s = per_scene.get((exp, version, scene))
                if s is None:
                    vals.append(math.nan); texts.append('NA')
                else:
                    vals.append(GRID.index(s['best_tau']))
                    texts.append(str(s['best_tau']) + ('*' if len(s['near_optimal_tau']) > 1 else ''))
                    records.append(s)
            if not records:
                raise ValueError(f'No source record for plotted scene {scene}')
            if any(r['tags'] != records[0]['tags'] or r['log_token'] != records[0]['log_token'] for r in records):
                raise ValueError(f'Inconsistent official tags/log across versions: {scene}')
            matrix.append(vals); annotations.append(texts); tag_rows.append(records[0]['tags'])
        ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
        ax.set_xticks(range(len(groups)), [short_group(*g).replace(' ', '\n') for g in groups], fontsize=9)
        ax.xaxis.tick_top(); ax.tick_params(axis='x', pad=8, length=0)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.tick_params(axis='y', length=0)
        for row, vals in enumerate(matrix):
            for col, val in enumerate(vals):
                ax.text(col, row, annotations[row][col], ha='center', va='center', fontsize=8,
                        color='white' if math.isfinite(val) and val >= 3 else '#17232D')
        ax.set_title(f'{title}\n{len(names)} unique scenes', fontsize=12, pad=46)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # A dot means explicitly mentioned, blank means unannotated (not negative).
        tagax.set_xlim(-.5, len(TAGS) - .5); tagax.set_ylim(len(names) - .5, -.5)
        tagax.set_xticks(range(len(TAGS)), TAG_LABELS, rotation=50, ha='left', fontsize=8)
        tagax.xaxis.tick_top(); tagax.tick_params(axis='x', length=0, pad=7)
        tagax.set_yticks([])
        for row, tags in enumerate(tag_rows):
            for col, tag in enumerate(TAGS):
                if tag in tags:
                    tagax.scatter(col, row, s=16, color='#3E5567', marker='o')
            if row % 2 == 0:
                tagax.axhspan(row - .5, row + .5, color='#F5F7F8', zorder=-1)
        for spine in tagax.spines.values():
            spine.set_visible(False)

    draw(main_ax, main_tag_ax, main_scenes, GROUPS[:4], 'Main34')
    draw(next_ax, next_tag_ax, next_scenes, GROUPS[4:], 'Next50')
    fig.suptitle('Best LPIPS timestep for each scene', y=.979, fontsize=17, weight='bold')
    fig.text(.5, .95, 'Post-hoc minima on the same five candidates; not a learned or heldout selection rule.', ha='center', fontsize=10)
    fig.legend(handles=[patches.Patch(facecolor=color, label=str(tau)) for tau, color in zip(GRID, TAU_COLORS)],
               title='Timestep (categorical colors)', loc='upper center', bbox_to_anchor=(.5, .935),
               ncol=5, frameon=False, fontsize=10, title_fontsize=9)
    fig.text(.09, .078, '*: multiple candidates within 0.001 LPIPS of the minimum. This is descriptive, not a practical-effect threshold.', fontsize=9)
    fig.text(.09, .055, 'Tag dots are official-description mentions. Blank tag cells are unannotated. Each scene appears once; tags are not summed.', fontsize=9)
    fig.text(.09, .032, 'All original splits are included for exploration. Missing dataset/scene cells are NA, not zero or a predicted timestep.', fontsize=9)
    return save(fig, '02_per_scene_best_tau', out, plt)


def oof_points(s):
    cv = s['cross_validation']; eligible = cv['eligible_tag_scenes_only']
    if eligible is None:
        return None, []
    metrics = eligible['metrics']
    delta = finite(metrics['tag_selected_with_fallback']['lpips'], 'eligible tag LPIPS') - finite(metrics['global_selected']['lpips'], 'eligible global LPIPS')
    folds = []
    for fold in cv['folds']:
        if fold['status'] != 'complete' or fold['fallback']:
            continue
        values = fold['heldout_metrics']['metrics']
        folds.append(finite(values['tag_selected_with_fallback']['lpips'], 'fold tag LPIPS') - finite(values['global_selected']['lpips'], 'fold global LPIPS'))
    if len(folds) != eligible['n_logs']:
        raise ValueError('OOF eligible fold/log count mismatch')
    return delta, folds


def plot_oof(summary, out, plt, ticker, lines):
    values = []
    for exp, version in GROUPS:
        for category in TYPE_CATEGORIES:
            s = summary.get((exp, version, category))
            if s:
                delta, folds = oof_points(s)
                if delta is not None:
                    values.extend([delta] + folds)
    xlimits = limits(values, minimum_span=.002, symmetric=True)
    fig, axes = plt.subplots(1, 5, figsize=(17.4, 7.6), sharey=True)
    fig.subplots_adjust(left=.145, right=.985, top=.78, bottom=.19, wspace=.22)
    for ax, (exp, version) in zip(axes, GROUPS):
        ax.axvline(0, color='#777777', linewidth=.8, zorder=0)
        for y, category in enumerate(TYPE_CATEGORIES):
            s = summary.get((exp, version, category))
            if s is None:
                ax.text(.04, y, 'NA: no tagged scenes', transform=ax.get_yaxis_transform(), fontsize=8,
                        va='center', color='#7A7A7A', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
                continue
            delta, folds = oof_points(s)
            if delta is None:
                ax.text(.04, y, f'NA: {s["n_scenes"]} scenes / {s["n_logs"]} logs', transform=ax.get_yaxis_transform(),
                        fontsize=8, va='center', color='#7A7A7A', bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
                continue
            eligible = s['cross_validation']['eligible_tag_scenes_only']
            # Deterministic small vertical offsets reveal coincident per-log points.
            jitters = [((i % 5) - 2) * .035 for i in range(len(folds))]
            ax.scatter(folds, [y + j for j in jitters], s=15, color='#9D9D9D', alpha=.7, zorder=2)
            ax.scatter([delta], [y], s=59, color=COLORS[(exp, version)], marker='s' if version == '5k' else 'o',
                       edgecolors='white', linewidths=.6, zorder=3)
            ax.text(.03, y - .28, f'{eligible["n_scenes"]} scenes / {eligible["n_logs"]} logs',
                    transform=ax.get_yaxis_transform(), fontsize=7.5, color='#505050', va='center')
        ax.set_xlim(*xlimits); ax.set_ylim(len(TYPE_CATEGORIES) - .55, -.65)
        ax.set_yticks(range(len(TYPE_CATEGORIES)), [LABELS[c] for c in TYPE_CATEGORIES], fontsize=9)
        ax.set_title(short_group(exp, version) + '\n' + support(summary[(exp, version, 'all')]), fontsize=11, pad=12)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
        span = xlimits[1] - xlimits[0]
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f' if span < .025 else '%.3f'))
        ax.tick_params(axis='x', labelsize=8); ax.tick_params(axis='y', length=0)
        ax.set_xlabel('OOF delta LPIPS', fontsize=9)
        ax.grid(axis='x', color='#E6E6E6', linewidth=.6)
        ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.suptitle('Does scene-type selection improve results on heldout logs?', y=.98, fontsize=16, weight='bold')
    fig.text(.5, .92, 'Delta = type-selected LPIPS - global-selected LPIPS. Negative is better. Both timesteps are selected using other logs.', ha='center', fontsize=10)
    fig.legend(handles=[lines.Line2D([], [], marker='o', linestyle='None', color='#0072B2', markersize=7, label='Eligible-scene mean'),
                        lines.Line2D([], [], marker='o', linestyle='None', color='#9D9D9D', markersize=4, label='Heldout-log mean')],
               loc='upper center', bbox_to_anchor=(.5, .89), ncol=2, frameon=False, fontsize=10)
    fig.text(.145, .115, 'Only folds with >=2 other same-tag logs are plotted as type evidence. NA groups fall back to global selection; fallback zeros are not plotted.', fontsize=9)
    fig.text(.145, .08, 'Colored means weight heldout scenes equally; gray dots summarize individual heldout logs. Counts refer to eligible scenes/logs. No significance claim.', fontsize=9)
    fig.text(.145, .045, 'All original splits are exploratory CV. Types overlap; the points do not form an additive multi-label policy. Next50 is not a large independent external test.', fontsize=9)
    return save(fig, '03_oof_type_vs_global', out, plt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/summary.json')
    parser.add_argument('--protocol', type=Path, default=ROOT / 'audit/protocol.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/figures')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    report, summary, per_scene, source_receipt = validate(args.report, args.protocol)
    if args.validate_only:
        print(json.dumps({'status': 'valid_complete_real_report', 'sources': source_receipt}, ensure_ascii=False))
        return
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, ticker, colors, patches, lines
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.facecolor': 'white',
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False})
    args.out.mkdir(parents=True, exist_ok=True)
    files = []
    files += plot_type_curves(summary, args.out, plt, ticker)
    files += plot_scene_heatmap(report, per_scene, args.out, plt, colors, patches)
    files += plot_oof(summary, args.out, plt, ticker, lines)
    receipt = {'status': 'rendered_pending_visual_review', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'script_sha256': sha(__file__), 'matplotlib_version': matplotlib.__version__, 'sources': source_receipt,
               'background': 'white', 'outputs': files,
               'interpretation': ['Plot 1/2 are descriptive same-data minima; plot 3 is actual heldout-log selection.',
                                  'Negative delta LPIPS is better in plots 1 and 3.',
                                  'Figure 2 uses categorical colors at the actual candidate labels, not a continuous timestep scale.',
                                  'Unsupported tag rules are NA; fallback-to-global is not evidence for a tag rule.',
                                  'No synthetic scores, fabricated predictions, confidence intervals or p-values are introduced.']}
    (args.out / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': 'rendered_pending_visual_review', 'n_figures': 3, 'files': [f['path'] for f in files]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
