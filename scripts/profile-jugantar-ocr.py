"""Report aggregate structural statistics for the Jugantar OCR fields."""

import argparse
import collections
import csv
import json
import runpy
import unicodedata
from pathlib import Path


def has_bengali_letter(text):
    return any('\u0980' <= ch <= '\u09ff' and unicodedata.category(ch).startswith('L') for ch in text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Folder containing the eight checked exports')
    parser.add_argument('--manifest', type=Path, required=True, help='Issue-level split-manifest.csv')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    audit = runpy.run_path(str(Path(__file__).with_name('audit-jugantar.py')))
    with args.manifest.open(encoding='utf-8-sig', newline='') as manifest:
        splits = {row['scan']: row['split'] for row in csv.DictReader(manifest)}
    total = collections.Counter()
    by_label = collections.defaultdict(collections.Counter)
    by_split = collections.defaultdict(collections.Counter)
    stored_origin = collections.Counter()
    for filename in audit['FILES'].values():
        with (args.source / filename).open(encoding='utf-8-sig') as source:
            tasks = json.load(source)
        for task in tasks:
            split = splits.get(audit['stable_name'](task), 'unmatched')
            active = [a for a in task.get('annotations', []) if not a.get('was_cancelled')]
            current = max(active, key=lambda a: (bool(a.get('ground_truth')), a.get('updated_at') or ''), default={})
            results = current.get('result', [])
            texts = {
                item['id']: item for item in results
                if item.get('type') == 'textarea' and item.get('id') and audit['get_text'](item)
            }
            for item in results:
                if item.get('type') != 'rectanglelabels':
                    continue
                labels = item.get('value', {}).get('rectanglelabels', [])
                if len(labels) != 1 or labels[0] not in audit['CLASSES'] or labels[0] == 'Image':
                    continue
                record = texts.get(item.get('id'), {})
                text_value = audit['get_text'](record)
                counts = collections.Counter(text_regions=1)
                if text_value:
                    counts['nonempty_linked'] += 1
                    stored_origin[record.get('origin') or 'unspecified'] += 1
                    counts['contains_bengali_letter'] += has_bengali_letter(text_value)
                    counts['explicit_multiline_field'] += len(text_value.splitlines()) > 1
                    counts['known_placeholder'] += text_value.casefold() in audit['PLACEHOLDERS']
                    counts['nfc_changes'] += unicodedata.normalize('NFC', text_value) != text_value
                for group in (total, by_label[labels[0]], by_split[split]):
                    group.update(counts)
        del tasks
    summary = {
        'scope': 'Selected Label Studio annotations on the eight checked exports, joined by task and region ID',
        'total': total,
        'by_label': by_label,
        'by_split': by_split,
        'textarea_origin': stored_origin,
        'interpretation': 'Presence, Bengali characters, Unicode and line breaks are structural indicators. Origin tags do not certify human review. A field with no line break may still describe a multi-line crop.',
    }
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
