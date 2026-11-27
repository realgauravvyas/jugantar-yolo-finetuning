import base64
import collections
import hashlib
import io
import itertools
import json
import math
import random
import re
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / 'source-exports'
SCRATCH = ROOT / 'audit'
CACHED_SCANS = ROOT / 'data' / 'remote-scans'
CLASSES = ('Headline', 'Subtitle', 'BodyText', 'Image', 'Caption')
FILES = {
    'Abhinav': 'ann-abhinav.json', 'Advay': 'ann-advay.json',
    'Agniva': 'ann-agniva.json', 'Anish': 'ann-anish.json', 'Gaurav': 'ann-gaurav.json',
    'Rajdip': 'ann-rajdip-checked.json', 'Shreyosee': 'ann-shreyosee.json',
    'Sritama': 'ann-sritama.json',
}
PALETTE = dict(zip(CLASSES, ('#ed2525', '#f58c18', '#215cda', '#943ac5', '#07852a')))
PLACEHOLDERS = {'[ocr failed]', '[ocr pending]', '[no text]', '[not available]', '[illegible]', '[unreadable]', 'ocr pending', 'none', 'n/a', '...'}


def stable_name(task):
    data = task.get('data', {})
    image = data.get('image', '')
    candidates = [data.get(k) for k in ('source_file','filename','original_filename','page')]
    candidates.extend([unquote(image) if not image.startswith('data:') else None, task.get('file_upload')])
    for candidate in candidates:
        if not isinstance(candidate,str):
            continue
        match = re.search(r'1946[-_]\d{2}[-_]\d{2}[_-]page[_-]\d+\.(?:jpg|jpeg|png)', candidate, re.I)
        if match:
            return match[0].lower()
    return f"task-{task.get('id')}"


def scan(data, name):
    image = data.get('image', '')
    if image.startswith('data:'):
        return base64.b64decode(image.partition(',')[2], validate=True)
    if image.startswith(('https://', 'http://')):
        path = CACHED_SCANS / name
        if path.is_file():
            return path.read_bytes()
        raise ValueError(f'place an authorised local copy of {name} in {CACHED_SCANS}')
    raise ValueError('no resolvable original image')


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    area = max(0, min(ax+aw, bx+bw)-max(ax,bx)) * max(0, min(ay+ah, by+bh)-max(ay,by))
    return area / (aw * ah + bw * bh - area)


def get_text(result):
    value = result.get('value', {}).get('text', [])
    if isinstance(value, str):
        return value.strip()
    return '\n'.join(s.strip() for s in value if isinstance(s, str) and s.strip())


def inspect_task(owner, task):
    name = stable_name(task)
    tally = collections.Counter()
    active = [anno for anno in task.get('annotations', []) if not anno.get('was_cancelled')]
    tally['multiple_active'] = len(active) > 1
    tally['ground_truth_flag'] = any(a.get('ground_truth') for a in active)
    current = max(active, key=lambda a: (bool(a.get('ground_truth')), a.get('updated_at') or ''), default={})
    results = current.get('result', [])
    boxes = [r for r in results if r.get('type') == 'rectanglelabels']
    text_records = [r for r in results if r.get('type') == 'textarea' and get_text(r)]
    texts = {r.get('id'): get_text(r) for r in text_records if r.get('id')}
    ids = collections.Counter(b.get('id') for b in boxes)
    tally['missing_box_id'] = ids[None]
    tally['duplicate_box_id'] = sum(n-1 for identifier,n in ids.items() if identifier)
    tally['unlinked_text_ids'] = len(texts.keys() - ids.keys())
    tally['multiple_text_same_id'] = sum(bool(r.get('id')) for r in text_records) - len(texts)
    names = collections.Counter()
    origins = collections.Counter()
    rescaled_height = collections.defaultdict(list)
    validated = []
    digest = thumb_hash = None
    width = height = 0
    raw = None
    try:
        raw = scan(task.get('data', {}), name)
        with Image.open(io.BytesIO(raw)) as im:
            if im.getexif().get(274, 1) != 1:
                tally['exif_rotated_image'] += 1
            width, height = im.size
            im.load()
            digest = hashlib.sha256(raw).hexdigest()
            tiny = im.convert('L').resize((17,16), Image.Resampling.LANCZOS)
            pixels = list(tiny.getdata())
            thumb_hash = sum((pixels[y*17+x] > pixels[y*17+x+1]) << (y*16+x) for y in range(16) for x in range(16))
    except Exception:
        tally['unreadable_or_missing_scan'] += 1

    for box in boxes:
        v = box.get('value', {})
        cs = v.get('rectanglelabels', [])
        names.update(cs)
        origins[box.get('origin') or 'unspecified'] += 1
        tally['non_single_label'] += len(cs) != 1
        tally['out_of_schema'] += any(c not in CLASSES for c in cs)
        tally['rotated_rectangle'] += bool(v.get('rotation',0) or box.get('image_rotation',0))
        if width and height:
            tally['mismatched_image_dimensions'] += (box.get('original_width'),box.get('original_height')) != (width,height)
        geo = tuple(v.get(k) for k in ('x','y','width','height'))
        if not all(isinstance(g,(int,float)) and math.isfinite(g) for g in geo) or geo[2] <= 0 or geo[3] <= 0:
            tally['invalid_geometry'] += 1
            continue
        x,y,w,h = geo
        excursion = max(0,-x,-y,x+w-100,y+h-100)
        if excursion > 1e-6:
            tally['outside_page'] += 1
        if excursion > 0.1:
            tally['outside_page_gt_0_1pp'] += 1
        if excursion > 1:
            tally['outside_page_gt_1pp'] += 1
        if len(cs) == 1 and cs[0] in CLASSES:
            c = cs[0]
            validated.append((c,geo))
            if c != 'Image':
                tally['text_boxes'] += 1
                if width and height:
                    scaled_height = 1024*h/100*min(height/width, 1)
                    rescaled_height[c].append(scaled_height)
                    tally['text_height_lt8_at1024'] += scaled_height < 8
                    tally['text_height_lt16_at1024'] += scaled_height < 16
                text = texts.get(box.get('id'), '')
                if text:
                    tally['with_text'] += 1
                    contains_bengali = bool(re.search('[\u0980-\u09ff]', text))
                    tally['text_with_no_bengali_codepoints'] += not contains_bengali
                    tally['known_placeholder_text'] += text.casefold() in PLACEHOLDERS
            else:
                tally['image_with_text'] += bool(texts.get(box.get('id')))

    repeated = set()
    for c, g in validated:
        key = c, tuple(round(n, 6) for n in g)
        tally['duplicate_geometry_same_label'] += key in repeated
        repeated.add(key)

    flagged = []
    for (c,g),(d,k) in itertools.combinations(validated,2):
        if g[0] >= k[0]+k[2] or k[0] >= g[0]+g[2] or g[1] >= k[1]+k[3] or k[1] >= g[1]+g[3]:
            continue
        iou = overlap(g,k)
        if iou >= 0.8:
            kind = 'overlap_same_class_iou80' if c==d else 'overlap_diff_class_iou80'
            tally[kind] += 1
            if c != d:
                flagged.append([c,d,round(iou,4)])
    return dict(owner=owner,name=name,source=task.get('id'),count=len(boxes),labels=dict(names),origins=dict(origins),
                tallies=dict(tally),height_summary={c: [len(s), sum(n<8 for n in s), sum(n<16 for n in s)] for c,s in rescaled_height.items()},
                digest=digest,dhash=thumb_hash,shape=[width,height],conflicts=flagged),validated,raw


def save_overlay(owner, name, raw, boxes):
    if raw is None:
        return
    with Image.open(io.BytesIO(raw)) as source:
        im = source.convert('RGB')
    im.thumbnail((890,1050), Image.Resampling.LANCZOS)
    view = Image.new('RGB',(im.width,im.height+74),'#fff')
    view.paste(im,(0,74))
    draw = ImageDraw.Draw(view)
    font = ImageFont.truetype('arial.ttf',16)
    draw.text((10,8),f'{owner}  |  {name}  |  {len(boxes)} boxes',fill='#202123',font=font)
    for i, (c,color) in enumerate(PALETTE.items()):
        x=10+i*112
        draw.line((x,43,x+15,43),fill=color,width=3)
        draw.text((x+20,32),c,fill='#202123',font=font)
    for c, (x,y,w,h) in boxes:
        draw.rectangle((x*im.width/100, 74+y*im.height/100, (x+w)*im.width/100, 74+(y+h)*im.height/100),outline=PALETTE[c],width=2)
    view.save(SCRATCH / f'{owner}-{name}.png')


def main():
    missing = [filename for filename in FILES.values() if not (SOURCES / filename).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing checked exports under {SOURCES}: {", ".join(missing)}')
    SCRATCH.mkdir(parents=True, exist_ok=True)
    rows = []
    for owner, f in FILES.items():
        path = SOURCES / f
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        with ThreadPoolExecutor(max_workers=12 if owner=='Agniva' else 4) as pool:
            batch = [item for item in pool.map(lambda t: inspect_task(owner,t),data)]
        batch.sort(key=lambda item: item[0]['name'])
        annotated = [i for i,item in enumerate(batch) if item[0]['count'] and item[0]['digest']]
        if annotated:
            sample = {random.Random(f'20261128:{owner}').choice(annotated)}
            for kind in ['overlap_diff_class_iou80','outside_page_gt_0_1pp']:
                idx = max(annotated,key=lambda i:batch[i][0]['tallies'].get(kind,0))
                if batch[idx][0]['tallies'].get(kind,0):
                    sample.add(idx)
            for idx in annotated:
                if not batch[idx][0]['labels'].get('Image') and not batch[idx][0]['labels'].get('Caption'):
                    sample.add(idx)
                    break
            for i in sample:
                row,box,raw = batch[i]
                save_overlay(owner,row['name'],raw,box)
        rows.extend(row for row,_,_ in batch)
        print(f'{owner}: {len(batch)} pages, {sum(row["count"] for row,_,_ in batch)} rectangles', flush=True)
        del batch, data

    suffix_groups = collections.defaultdict(list)
    hash_groups = collections.defaultdict(list)
    for row in rows:
        suffix_groups[row['name']].append([row['owner'],row['count']])
        if row['digest']:
            hash_groups[row['digest']].append([row['owner'],row['name'],row['count']])
    issues = collections.defaultdict(set)
    for row in rows:
        if re.match(r'1946-\d\d-\d\d',row['name']):
            issues[row['name'][:10]].add(row['owner'])
    good = [r for r in rows if r['dhash'] is not None]
    close = [(a['name'],b['name'],(a['dhash']^b['dhash']).bit_count()) for a,b in itertools.combinations(good,2)
             if a['digest']!=b['digest'] and (a['dhash']^b['dhash']).bit_count() <= 8]
    for r in rows:
        r.pop('dhash')
    evidence = dict(rows=rows, duplicate_names={k:v for k,v in suffix_groups.items() if len(v)>1},
                    byte_duplicates=[g for g in hash_groups.values() if len(g)>1], close_visual_hashes=close,
                    date_groups=len(issues), issue_dates_shared_by_batches={k:sorted(v) for k,v in issues.items() if len(v)>1})
    (SCRATCH/'audit.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
