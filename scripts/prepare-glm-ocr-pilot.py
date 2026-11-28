"""Create local crop–text pairs for a small, weak-label Jugantar OCR pilot."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path
import random
import runpy
import unicodedata

from PIL import Image, ImageOps


def clean(text):
    return '\n'.join(' '.join(line.split()) for line in unicodedata.normalize('NFC', text).splitlines() if line.strip())


def accept(text):
    letters = [ch for ch in text if unicodedata.category(ch).startswith('L')]
    bengali = sum('\u0980' <= ch <= '\u09ff' for ch in letters)
    return bengali >= 3 and 5 * bengali >= 4 * len(letters) and len(text) <= 140 and text.count('\n') <= 1


def samples(root):
    audit = runpy.run_path(str(root / 'github-repo/scripts/audit-jugantar.py'))
    with (root / 'data/split-manifest.csv').open(encoding='utf-8-sig', newline='') as file:
        split_map = {row['scan']: (row['split'], row['issue_date']) for row in csv.DictReader(file)}
    groups = defaultdict(list)
    seen = set()
    for filename in audit['FILES'].values():
        with (root / 'source-exports' / filename).open(encoding='utf-8-sig') as file:
            tasks = json.load(file)
        for task in tasks:
            page = audit['stable_name'](task)
            split, issue = split_map.get(page, ('', ''))
            if split not in {'train', 'val'}:
                continue
            active = [a for a in task.get('annotations', []) if not a.get('was_cancelled')]
            current = max(active, key=lambda a: (bool(a.get('ground_truth')), a.get('updated_at') or ''), default={})
            fields = current.get('result', [])
            texts = {f.get('id'): f for f in fields if f.get('id') and f.get('type') == 'textarea'}
            for field in fields:
                if field.get('type') != 'rectanglelabels':
                    continue
                box = field['value']
                label = box.get('rectanglelabels', [])
                if label not in (['Headline'], ['Subtitle']):
                    continue
                record = texts.get(field.get('id'), {})
                origin = record.get('origin')
                if origin not in {'manual', 'prediction-changed'}:
                    continue
                text = clean(audit['get_text'](record))
                if not accept(text):
                    continue
                x, y, width, height = (box[k] for k in ('x', 'y', 'width', 'height'))
                if min(x, y) < 0 or min(width, height) <= 0 or x + width > 100.001 or y + height > 100.001:
                    continue
                key = (page, *(round(v, 2) for v in (x, y, width, height)))
                if key in seen:
                    continue
                seen.add(key)
                groups[split].append({'page': page, 'issue': issue, 'region': str(field['id']),
                                      'label': label[0], 'saved_origin': origin, 'text': text,
                                      'box': [x, y, width, height]})
        del tasks
    return groups


def select(items, seed):
    generator = random.Random(seed)
    groups = defaultdict(list)
    for item in items:
        groups[item['issue']].append(item)
    queues = deque()
    keys = sorted(groups)
    generator.shuffle(keys)
    for key in keys:
        generator.shuffle(groups[key])
        queues.append(deque(groups[key]))
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def write_crops(items, limit, root, output, split):
    rows = []
    folder = output / split
    folder.mkdir(parents=True)
    for item in select(items, 1946):
        with Image.open(root / 'data/images' / item['page']) as original:
            image_width, image_height = original.size
            x, y, width, height = item['box']
            left, top = round(x * image_width / 100), round(y * image_height / 100)
            right = min(image_width, round((x + width) * image_width / 100))
            bottom = min(image_height, round((y + height) * image_height / 100))
            if right - left < 40 or bottom - top < 11 or right - left < 1.4 * (bottom - top):
                continue
            crop = ImageOps.expand(original.crop((left, top, right, bottom)).convert('RGB'), border=4, fill='white')
            crop.thumbnail((768, 200), Image.Resampling.LANCZOS)
        name = f'{len(rows) + 1:04}.png'
        crop.save(folder / name)
        rows.append({**item, 'crop': f'{split}/{name}'})
        if len(rows) == limit:
            break
    if len(rows) < limit:
        raise ValueError(f'{split} has only {len(rows)} eligible pairs, expected {limit}')
    with (output / f'{split}.jsonl').open('w', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'selected': len(rows), 'issues': len({r['issue'] for r in rows}),
            'labels': dict(Counter(r['label'] for r in rows)), 'origins': dict(Counter(r['saved_origin'] for r in rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--training-pairs', type=int, default=320)
    parser.add_argument('--validation-pairs', type=int, default=48)
    args = parser.parse_args()
    groups = samples(args.root)
    print('Candidate pairs by split:', {split: len(items) for split, items in groups.items()}, flush=True)
    summary = {split: write_crops(groups[split], size, args.root, args.output, split)
               for split, size in [('train', args.training_pairs), ('val', args.validation_pairs)]}
    summary['reference_status'] = 'Saved annotation text. Origin flags and filtering do not certify independent review.'
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
