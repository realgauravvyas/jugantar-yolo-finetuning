"""Produce paired issue-bootstrap comparisons to the unmodified IndicDLP checkpoint."""

import csv
import importlib
import json
from pathlib import Path

import numpy as np


evaluation = importlib.import_module('evaluate-jugantar')
ROOT = Path(__file__).resolve().parent.parent
BASE = '00-indicdlp-original-1024'


def restore(path, count):
    match = []
    for page in range(count):
        items = []
        for c in range(len(evaluation.TARGET)):
            left,right = path[f'offsets{c}'][page:page+2]
            items.append((path[f'conf{c}'][left:right],path[f'hits{c}'][left:right],int(path[f'ngt{c}'][page])))
        match.append(items)
    return match


def clustered_bootstrap(entries, dates):
    unique = np.unique(dates)
    groups = [np.flatnonzero(dates==d).tolist() for d in unique]
    rng = np.random.default_rng(42)
    values = {name:[] for name in entries if name!=BASE}
    if BASE not in entries:
        return {}
    for sample in rng.integers(0,len(groups),(1000,len(groups))):
        ids = [page for group in sample for page in groups[group]]
        # A replicate without a reference instance of every class has a different macro estimand.
        if any(not sum(entries[BASE][p][c][2] for p in ids) for c in range(len(evaluation.TARGET))):
            continue
        base = evaluation.ap_summary([entries[BASE][i] for i in ids])['mean_ap50_95']
        for name in values:
            ap = evaluation.ap_summary([entries[name][i] for i in ids])['mean_ap50_95']
            values[name].append(100*(ap-base))
    return {name:(np.quantile(sample,[0.025,0.975]).tolist(),len(sample)) for name,sample in values.items() if sample}


def main():
    paths = sorted((ROOT/'runs').glob('*/evaluation/metrics.json'))
    inventory = {}
    matches = {}
    issue_dates = None
    for path in paths:
        name = path.parent.parent.name
        details = json.loads(path.read_text(encoding='utf-8'))
        with np.load(path.with_name('test-matches.npz')) as cached:
            dates = cached['issues']
            if issue_dates is not None and not np.array_equal(issue_dates,dates):
                raise ValueError('Test pages differ between models')
            issue_dates = dates
            matches[name]=restore(cached,len(dates))
        inventory[name]=details['results']
    if not inventory:
        return
    conf = clustered_bootstrap(matches, issue_dates)
    baseline=inventory.get(BASE,{}).get('test',{}).get('mean_ap50_95')
    ranking=[]
    for name,stats in inventory.items():
        test = stats['test']
        interval,count=conf.get(name,([None,None],None))
        ranking.append(dict(experiment=name,validation_map50_95=100*stats['val']['mean_ap50_95'],
                            test_map50_95=100*test['mean_ap50_95'],test_map50=100*test['mean_ap50'],
                            test_map75=100*test['mean_ap75'],test_delta_vs_original_points=(100*(test['mean_ap50_95']-baseline)) if baseline is not None else None,
                            proxy_ci95_lower=interval[0],proxy_ci95_upper=interval[1],bootstrap_samples=count,
                            subtitle_ap50_95=100*test['per_class']['Subtitle']['ap50_95'],
                            caption_ap50_95=100*test['per_class']['Caption']['ap50_95'],
                            inference_median_ms=test['inference_median_ms']))
    ranked=sorted(ranking,key=lambda r:-r['validation_map50_95'])
    root=ROOT/'reports'
    root.mkdir(exist_ok=True)
    with (root/'overnight-result-summary.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(ranked[0]))
        writer.writeheader()
        writer.writerows(ranked)
    title='## Overnight fine-tuning results\n\n'
    caveat=('These scores measure agreement with the existing Label Studio exports on 108 issue-disjoint test pages. '
            'This test set still contains model-assisted annotations and is provisional. '
            'The validation split was used for checkpoint selection and for ordering the runs below. '
            'All models were evaluated at 1024 px with the same metrics and prediction cap. '
            'Confidence intervals resample the 14 test issues as clusters.\n\n')
    header='| Experiment | Val mAP50–95 | Test mAP50–95 | Change vs. original | Proxy 95% CI | Test AP75 | Subheading AP | Caption AP | GPU ms/image |\n'
    separator='|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    lines=[]
    for row in ranked:
        delta='—' if row['test_delta_vs_original_points'] is None or row['experiment']==BASE else f"{row['test_delta_vs_original_points']:+.2f}"
        bounds='—' if row['proxy_ci95_lower'] is None else f"{row['proxy_ci95_lower']:+.2f} to {row['proxy_ci95_upper']:+.2f}"
        lines.append(f"| {row['experiment']} | {row['validation_map50_95']:.2f} | {row['test_map50_95']:.2f} | {delta} | {bounds} | {row['test_map75']:.2f} | {row['subtitle_ap50_95']:.2f} | {row['caption_ap50_95']:.2f} | {row['inference_median_ms']:.1f} |")
    (root/'overnight-result-summary.md').write_text(title+caveat+header+separator+'\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
