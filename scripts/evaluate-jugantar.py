"""Score fixed, issue-separated validation and test exports with explicit class mapping."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
TARGET = ('Headline', 'Subtitle', 'BodyText', 'Image', 'Caption')
IOU = np.round(np.arange(0.5, 0.96, 0.05), 2)
BASELINE_MAPPING = {
    'headline':'Headline', 'sub-headline':'Subtitle', 'subsub-headline':'Subtitle',
    'chapter-title':'Subtitle', 'section-title':'Subtitle', 'sub-section-title':'Subtitle',
    'subsub-section-title':'Subtitle', 'paragraph':'BodyText', 'quote':'BodyText',
    'sidebar':'BodyText', 'footnote':'BodyText', 'author':'BodyText',
    'ordered-list':'BodyText', 'sub-ordered-list':'BodyText', 'subsub-ordered-list':'BodyText',
    'unordered-list':'BodyText', 'sub-unordered-list':'BodyText', 'subsub-unordered-list':'BodyText',
    'figure':'Image', 'figure-caption':'Caption', 'table-caption':'Caption',
}


def iou_matrix(a,b):
    intersection = np.clip(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0,None).prod(2)
    area_a = (a[:,2:]-a[:,:2]).prod(1)
    area_b = (b[:,2:]-b[:,:2]).prod(1)
    return intersection / np.maximum(area_a[:,None]+area_b[None,:]-intersection,1e-12)


def read_labels(path,width,height):
    items = []
    for line in path.read_text().splitlines():
        k,cx,cy,w,h = (float(v) for v in line.split())
        items.append((int(k), [(cx-w/2)*width,(cy-h/2)*height,(cx+w/2)*width,(cy+h/2)*height]))
    return items


def per_image_match(predictions, targets):
    matched = []
    for idx in range(len(TARGET)):
        pr = sorted((x for x in predictions if x[0]==idx),key=lambda p:-p[1])
        gt = [b for k,b in targets if k==idx]
        confidence = np.array([x[1] for x in pr], dtype='float32')
        hits = np.zeros((len(pr),len(IOU)),dtype='uint8')
        if gt and pr:
            ious = iou_matrix(np.array([x[2] for x in pr]),np.array(gt))
            for col, threshold in enumerate(IOU):
                candidates = ious.copy()
                for row in range(len(pr)):
                    j = int(candidates[row].argmax())
                    if candidates[row,j] >= threshold:
                        hits[row,col] = 1
                        candidates[:,j] = -1
        matched.append((confidence,hits,len(gt)))
    return matched


def ap_summary(data):
    per_class = {}
    for i,c in enumerate(TARGET):
        conf,hits,n_targets = zip(*(x[i] for x in data))
        count = sum(n_targets)
        scores = np.concatenate(conf)
        matched = np.concatenate(hits)
        rank = np.argsort(-scores,kind='stable')
        tp = np.cumsum(matched[rank],axis=0)
        ap = np.zeros(len(IOU))
        if len(tp) and count:
            precision = tp/np.arange(1,len(tp)+1)[:,None]
            recall = tp/count
            precision = np.maximum.accumulate(precision[::-1],axis=0)[::-1]
            grid = np.linspace(0,1,101)
            for k in range(len(IOU)):
                indexes = np.searchsorted(recall[:,k],grid,side='left')
                ap[k] = np.append(precision[:,k],0)[indexes].mean()
        selected = scores >= 0.25
        correct = int(matched[selected,0].sum())
        per_class[c] = dict(n_gt=count,ap50=float(ap[0]),ap75=float(ap[5]),ap50_95=float(ap.mean()),
                            recall50_conf025=correct/count if count else None,
                            precision50_conf025=correct/int(selected.sum()) if selected.any() else None)
    seen = [vals for vals in per_class.values() if vals['n_gt']]
    return {**{f'mean_{m}':float(np.mean([c[m] for c in seen])) for m in ('ap50','ap75','ap50_95')},'per_class':per_class}


def save_match_cache(destination, matching, dates):
    arrays = {'issues':np.array(dates)}
    for i in range(len(TARGET)):
        conf,hits,n_targets = zip(*(p[i] for p in matching))
        arrays[f'conf{i}'] = np.concatenate(conf)
        arrays[f'hits{i}'] = np.concatenate(hits)
        arrays[f'offsets{i}'] = np.cumsum([0]+[len(c) for c in conf])
        arrays[f'ngt{i}'] = np.array(n_targets)
    np.savez_compressed(destination,**arrays)


def evaluate(model, split, imgsz, output, mapping):
    data=ROOT/'data'
    paths=(data/f'{split}.txt').read_text(encoding='utf-8').splitlines()
    predictions = model.predict(source=str(data/f'{split}.txt'), imgsz=imgsz, conf=0.001, iou=0.7,max_det=300,
                                device=0,half=True,stream=True,verbose=False,batch=1)
    per_page=[]
    all_detections=[]
    for picture in predictions:
        name=Path(picture.path).name
        width,height=picture.orig_shape[::-1]
        gt=read_labels(data/'labels'/f'{Path(name).stem}.txt',width,height)
        detections=[(mapping[int(k)],float(s),b) for k,s,b in zip(picture.boxes.cls.tolist(),
                     picture.boxes.conf.tolist(),picture.boxes.xyxy.tolist()) if int(k) in mapping]
        per_page.append(per_image_match(detections,gt))
        all_detections.append(dict(page=name,issue=name[:10],shape=[height,width],speed_ms=picture.speed,
                                   predictions=detections,ground_truth=gt))
    if [x['page'] for x in all_detections] != [Path(p).name for p in paths]:
        raise RuntimeError('Prediction order or coverage differs from the fixed file list')
    dates=[x['issue'] for x in all_detections]
    score=dict(**ap_summary(per_page), pages=len(per_page), issues=len(set(dates)), imgsz=imgsz,
               inference_median_ms=median(x['speed_ms']['inference'] for x in all_detections[1:]))
    print(split, json.dumps(score),flush=True)
    (output/f'{split}-predictions.json').write_text(json.dumps(all_detections,separators=(',',':')),encoding='utf-8')
    save_match_cache(output/f'{split}-matches.npz',per_page,dates)
    return score


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--imgsz',type=int,default=1024)
    args=parser.parse_args()
    from ultralytics import YOLO

    model=YOLO(str(ROOT/args.weights))
    final_model={k:v for k,v in model.names.items() if v in TARGET}
    names=final_model if set(final_model.values())==set(TARGET) else {
        k:BASELINE_MAPPING[v] for k,v in model.names.items() if v in BASELINE_MAPPING}
    if set(names.values()) != set(TARGET):
        raise ValueError(f'Checkpoint class mapping does not cover all five classes: {model.names}')
    mapping={k:TARGET.index(v) for k,v in names.items()}
    output=ROOT/'runs'/args.name/'evaluation'
    output.mkdir(parents=True,exist_ok=True)
    payload={ 'checkpoint':args.weights, 'reported_against':'Existing annotations on issue-disjoint pages; proxy labels, not independent ground truth',
              'model_to_five_classes':{model.names[i]:n for i,n in names.items()},'results':{} }
    for split in ('val','test'):
        payload['results'][split]=evaluate(model,split,args.imgsz,output,mapping)
    (output/'metrics.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
