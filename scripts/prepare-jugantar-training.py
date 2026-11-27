"""Build five-class YOLO inputs from checked Label Studio exports, keeping issues intact."""

import base64
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import yaml


HOME = Path(__file__).resolve().parent.parent
DATA = HOME / 'data'
SOURCES = HOME / 'source-exports'
CLASSES = ('Headline', 'Subtitle', 'BodyText', 'Image', 'Caption')
SEED = 42
PAGE_NAME = re.compile(r'1946-\d\d-\d\d_page_\d+\.jpg', re.I)


def source_name(task):
    data = task['data']
    image = data.get('image', '')
    fields = [data.get(key) for key in ('source_file', 'filename', 'original_filename', 'page')]
    if image.startswith('https://'):
        fields.append(unquote(image))
    fields.append(task.get('file_upload'))
    for value in fields:
        match = PAGE_NAME.search(value) if isinstance(value, str) else None
        if match:
            return match[0].lower()
    raise ValueError(f'Unrecognised scan filename for task {task.get("id")}')


def review_boxes(task):
    active = [a for a in task.get('annotations', []) if not a.get('was_cancelled')]
    selected = max(active, key=lambda a: (bool(a.get('ground_truth')), a.get('updated_at') or ''), default={})
    rows = set()
    labels = Counter()
    invalid = duplicate = 0
    for region in selected.get('result', []):
        if region.get('type') != 'rectanglelabels':
            continue
        value = region['value']
        kinds = value.get('rectanglelabels', [])
        vals = tuple(value.get(k) for k in ('x', 'y', 'width', 'height'))
        if len(kinds) != 1 or kinds[0] not in CLASSES or value.get('rotation') or region.get('image_rotation'):
            invalid += 1
            continue
        if not all(isinstance(n, (float, int)) and math.isfinite(n) for n in vals):
            invalid += 1
            continue
        x, y, w, h = vals
        if min(x, y) < -1e-6 or min(w, h) <= 0 or max(x + w, y + h) > 100 + 1e-6:
            invalid += 1
            continue
        ix = CLASSES.index(kinds[0])
        line = f'{ix} {(x+w/2)/100:.8f} {(y+h/2)/100:.8f} {w/100:.8f} {h/100:.8f}'
        if line in rows:
            duplicate += 1
        else:
            rows.add(line)
            labels[kinds[0]] += 1
    return sorted(rows), labels, invalid, duplicate


def get_split(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['issue_date']].append(row)
    dates = sorted(grouped)
    features = (*CLASSES, *sorted({r['batch'] for r in rows}), 'pages')
    vec = {}
    for date, items in grouped.items():
        counts = Counter()
        for row in items:
            counts.update(row['labels'])
            counts[row['batch']] += 1
        counts['pages'] = len(items)
        vec[date] = [counts[k] for k in features]
    total = [sum(v[i] for v in vec.values()) for i in range(len(features))]
    rng = random.Random(SEED)
    best = None
    for _ in range(2500):
        order = rng.sample(dates, len(dates))
        validation, test = order[:14], order[14:28]
        score = 0.0
        for subset in (validation, test):
            actual = [sum(vec[d][i] for d in subset) for i in range(len(features))]
            expected = [v / 8 for v in total]
            scale = [7 if feature == 'pages' else 2 if feature in ('Image','Caption') else 1 for feature in features]
            score += sum(w*((a-e)/max(1,e))**2 for a,e,w in zip(actual,expected,scale))
            if any(actual[i] == 0 for i in range(len(features))):
                score += 100
        if best is None or score < best[0]:
            best = score, set(validation), set(test)
    _, validation, test = best
    return {d: 'val' if d in validation else 'test' if d in test else 'train' for d in dates}


def main():
    audit = json.loads((HOME/'audit'/'audit.json').read_text(encoding='utf-8'))
    audits = {r['name']: r for r in audit['rows']}
    if len(audits) != len(audit['rows']):
        raise ValueError('Audit contains multiple rows for one scan')
    images = DATA / 'images'
    labels = DATA / 'labels'
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows = []
    page_hashes = set()
    used = set()
    exclusions = []
    tally = Counter()
    for path in sorted(SOURCES.glob('ann-*.json')):
        tasks = json.loads(path.read_text(encoding='utf-8-sig'))
        for task in tasks:
            name = source_name(task)
            if name in used:
                raise ValueError(f'Repeated page name: {name}')
            used.add(name)
            info = audits[name]
            encoded = task['data']['image']
            raw = base64.b64decode(encoded.split(',', 1)[1], validate=True) if encoded.startswith('data:') else (DATA/'remote-scans'/name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != info['digest'] or digest in page_hashes:
                raise ValueError(f'Image hash mismatch or duplicate: {name}')
            page_hashes.add(digest)
            lines, counts, invalid, duplicate = review_boxes(task)
            tally.update(invalid_boxes=invalid, exact_duplicate_boxes=duplicate)
            (images/name).write_bytes(raw)
            if not lines:
                exclusions.append({'scan':name,'reason':'No verified annotation; deliberately excluded as a negative training image'})
                continue
            (labels/Path(name).with_suffix('.txt')).write_text('\n'.join(lines)+'\n', encoding='ascii')
            conflicts = info['tallies'].get('overlap_diff_class_iou80',0)
            # The independently inspected ad on this page is retained in the full recipe only.
            flagged_ad = name == '1946-02-21_page_005.jpg'
            rows.append({'scan':name,'issue_date':name[:10],'batch':info['owner'], 'boxes':len(lines),
                         'cross_label_pairs_iou80':conflicts,'known_ad_label_issue':flagged_ad,
                         'in_conflict_screened_subset':not conflicts and not flagged_ad, 'labels':dict(counts)})
        print(f'Verified {len(tasks)} images in {path.name}', flush=True)
    if used != set(audits) or tally['invalid_boxes']:
        raise ValueError('The source files did not match the audited inventory, or new invalid boxes were found')
    splits = get_split(rows)
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r['scan']):
        row['split'] = splits[row['issue_date']]
        groups[row['split']].append(row)
    groups['train-screened'] = [r for r in groups['train'] if r['in_conflict_screened_subset']]
    summary = {}
    for name, group in groups.items():
        counts = Counter()
        for row in group:
            counts.update(row['labels'])
        if not all(counts[k] for k in CLASSES):
            raise ValueError(f'Class missing from {name}')
        summary[name] = dict(pages=len(group), issues=len({r['issue_date'] for r in group}), classes=dict(counts))
        (DATA/f'{name}.txt').write_text('\n'.join((images/r['scan']).as_posix() for r in group)+'\n', encoding='utf-8')
    for name, train in [('full','train'),('screened','train-screened')]:
        cfg = {'path':DATA.as_posix(),'train':f'{train}.txt','val':'val.txt','test':'test.txt',
               'names':dict(enumerate(CLASSES))}
        (DATA/f'jugantar-{name}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False), encoding='utf-8')
    with (DATA/'split-manifest.csv').open('w',newline='',encoding='utf-8') as output:
        columns = [k for k in rows[0] if k!='labels']+list(CLASSES)
        writer=csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in sorted(rows, key=lambda r:r['scan']):
            writer.writerow({**{k:v for k,v in row.items() if k!='labels'}, **{c:row['labels'].get(c,0) for c in CLASSES}})
    (DATA/'split-summary.json').write_text(json.dumps({'seed':SEED,'source_pages':len(used),'splits':summary,
           'structural_exclusions':exclusions,'deduplication':dict(tally)},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
