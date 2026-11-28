"""Export training curves and aggregate metrics without copying inputs or weights."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('epoch', 'time', 'train/box_loss', 'train/cls_loss', 'train/dfl_loss', 'train/l1_loss',
          'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)',
          'metrics/mAP50-95(B)', 'val/box_loss', 'val/cls_loss', 'val/dfl_loss', 'val/l1_loss')
REQUIRED = ('epoch', 'time', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)')


def read_epochs(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = [dict((k.strip(), v) for k, v in row.items() if k is not None) for row in csv.DictReader(f)]
    # A live run can leave the last CSV row incomplete while it is writing it.
    return [{key: row.get(key, '') for key in FIELDS} for row in rows if all(row.get(key) for key in REQUIRED)]


def draw_curve(run_name, epochs, destination):
    fig, ax = plt.subplots(figsize=(9.3, 4.2), layout='constrained')
    x = [int(row['epoch']) for row in epochs]
    for key, text, color in (('metrics/mAP50(B)', 'mAP50', '#58727e'),
                             ('metrics/mAP50-95(B)', 'mAP50–95', '#005c55')):
        y = [100 * float(row[key]) for row in epochs]
        ax.plot(x, y, linewidth=2.3, color=color, label=text)
        ax.scatter(x[-1], y[-1], color=color, s=28)
    ax.set(title='Validation scores by epoch', xlabel='Completed epoch', ylabel='mAP (points out of 100)', ylim=(0, 100))
    ax.set_xlim(0.5, max(x) + 0.6)
    ax.grid(axis='y', color='#dce6e8', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper left')
    ax.text(0.98, 0.97, run_name, fontsize=9, color='#405451', transform=ax.transAxes, ha='right', va='top')
    fig.savefig(destination, dpi=164, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT, help='Folder containing the original runs and reports directories')
    args = parser.parse_args()
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    runs = args.source / 'runs'
    seen = []
    tests = {}
    curve = None
    for run in sorted(runs.iterdir()):
        log = run / 'results.csv'
        if log.is_file() and (epochs := read_epochs(log)):
            filename = f'{run.name}-epochs.csv'
            with (out / filename).open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(epochs)
            best = max(epochs, key=lambda row: float(row['metrics/mAP50-95(B)']))
            seen.append((run.name, int(epochs[-1]['epoch']), int(best['epoch']), 100 * float(best['metrics/mAP50-95(B)']), filename))
            if curve is None and run.name.startswith('01-'):
                curve = out / 'validation-progress.png'
                draw_curve(run.name, epochs, curve)
        metrics = run / 'evaluation' / 'metrics.json'
        if metrics.is_file():
            tests[run.name] = json.loads(metrics.read_text(encoding='utf-8'))['results']

    updated = datetime.now().astimezone().strftime('%d %B %Y, %H:%M %Z')
    lines = ['# Results snapshot', '', f'Saved on {updated}.', '',
             'Training scores below use the 92 validation pages. The best epoch in this table is the one with the highest validation mAP50–95 recorded so far.', '',
             '| Run | Completed epochs | Best observed epoch | Best validation mAP50–95 | Log |',
             '|---|---:|---:|---:|---|']
    lines.extend(f'| `{name}` | {n} | {best} | {value:.2f} | [Epoch metrics]({log}) |' for name, n, best, value, log in seen)
    if curve is not None:
        lines.extend(['', '![Validation mAP during the first fine-tuning run](validation-progress.png)'])
    lines.extend(['', '## Held-out results', ''])
    if not tests:
        lines.append('Held-out evaluation is pending. The validation scores above cannot be used to claim an improvement over the original checkpoint.')
    else:
        (out / 'held-out-metrics.json').write_text(json.dumps(tests, indent=2), encoding='utf-8')
        lines.append('The [held-out metrics](held-out-metrics.json) measure agreement with the existing annotations on the issue-separated test set.')
        summary = args.source / 'reports' / 'overnight-result-summary.csv'
        if summary.is_file():
            (out / 'experiment-comparison.csv').write_bytes(summary.read_bytes())
            lines.extend(['', '[Paired comparison and intervals by issue](experiment-comparison.csv).'])
        pair_file = args.source / 'reports' / 'yolo26x-versus-yolo26m.json'
        if pair_file.is_file():
            pair = json.loads(pair_file.read_text(encoding='utf-8'))
            (out / 'yolo26x-versus-yolo26m.json').write_text(json.dumps(pair, indent=2), encoding='utf-8')
            low, high = pair['interval']
            lines.extend(['', f"YOLO26x scored {pair['change_map_points']:.2f} points above YOLO26m on the same test issues. "
                              f"The paired 95% interval was {low:.2f} to {high:.2f} points. "
                              '[Direct comparison](yolo26x-versus-yolo26m.json)'])
    lines.extend(['', 'The separate [YOLO26 compatibility check](yolo26-compatibility-check.json) confirms that both released checkpoints ran locally and could be configured with five output classes.', ''])
    (out / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Exported aggregate metrics for {len(seen)} training runs and {len(tests)} held-out evaluations to {out}')


if __name__ == '__main__':
    main()
