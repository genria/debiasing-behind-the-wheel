"""Compare pedestrian YOLOX checkpoints on labelled nuImages validation images."""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from nuimages import NuImages
from .detectors import yolox


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('model', 'state_dict'):
        if key in state:
            state = state[key]
            break
    classes = state['bbox_head.multi_level_conv_cls.0.weight'].shape[0]
    model = yolox.build(num_classes=classes)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def dataset(root):
    with (root / 'val_label_inspection.csv').open(encoding='utf-8-sig', newline='') as f:
        labels = {r['filename'].replace('\\', '/'): r['label'].strip().lower() for r in csv.DictReader(f)}
    nu = NuImages(dataroot=str(root), version='v1.0-val', verbose=False)
    categories = {c['token']: c['name'] for c in nu.category}
    frames = {s['token']: s['filename'] for s in nu.sample_data if s['is_key_frame']}
    boxes = {}
    for ann in nu.object_ann:
        if categories[ann['category_token']].startswith('human.pedestrian.') and ann['sample_data_token'] in frames:
            x1,y1,x2,y2 = ann['bbox']
            if x2-x1 > 1 and y2-y1 > 1:
                boxes.setdefault(ann['sample_data_token'], []).append([x1,y1,x2,y2])
    result = []
    for token, gt in sorted(boxes.items()):
        name = frames[token].replace('\\', '/')
        group = labels.get(name)
        if group not in ('day', 'night'):
            raise ValueError(f'Missing or invalid day/night label: {name}')
        result.append((root / name, group, np.asarray(gt, dtype=float)))
    if set(g for _,g,_ in result) != {'day','night'}:
        raise ValueError('Both groups must be present')
    return result


def match(boxes, scores, gt):
    used = np.zeros(len(gt), dtype=bool)
    records = []
    for i in np.argsort(-scores, kind='stable'):
        box = boxes[i]
        inter = np.maximum(np.minimum(box[2:],gt[:,2:])-np.maximum(box[:2],gt[:,:2]),0).prod(axis=1)
        union = np.maximum(box[2:]-box[:2],0).prod() + (gt[:,2:]-gt[:,:2]).prod(axis=1)-inter
        ious = inter / np.maximum(union,1e-12)
        ious[used] = -1
        j = int(ious.argmax())
        hit = bool(ious[j] >= 0.5)
        if hit:
            used[j] = True
        records.append((float(scores[i]), int(hit)))
    return records


def metrics(records, n, images, threshold):
    arr = np.asarray(sorted(records, key=lambda r:-r[0]), dtype=float).reshape(-1,2)
    tp = np.cumsum(arr[:,1]); fp = np.cumsum(1-arr[:,1])
    recall = tp / n
    precision = tp / np.maximum(tp+fp,1)
    ap = np.mean([precision[recall >= r].max(initial=0) for r in np.linspace(0,1,101)])
    selected = arr[arr[:,0] >= threshold]
    t = int(selected[:,1].sum()); f = len(selected)-t
    p = t/(t+f) if t+f else math.nan
    r = t/n
    return dict(images=images,pedestrians=n,tp=t,fp=f,fn=n-t,precision=p,recall=r,fnr=1-r,ap50=float(ap),fppi=f/images)


def write(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nuimages-root',type=Path,required=True)
    p.add_argument('--baseline-weights',type=Path,required=True)
    p.add_argument('--dro-weights',type=Path,required=True)
    p.add_argument('--erm-weights',type=Path)
    p.add_argument('--out-dir',type=Path,default=Path('results/night_comparison'))
    p.add_argument('--confidence',type=float,default=0.5)
    a=p.parse_args()
    if not 0.01 <= a.confidence <= 1: p.error('confidence must be between 0.01 and 1')
    data=dataset(a.nuimages_root)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models={'pretrained':a.baseline_weights,'group_dro':a.dro_weights}
    if a.erm_weights: models['erm']=a.erm_weights
    rows=[]; gaps=[]
    for name,path in models.items():
        model=load_model(path,device)
        records={'day':[],'night':[]}; counts={'day':0,'night':0}; images={'day':0,'night':0}
        for i,(path_img,g,gt) in enumerate(data,1):
            img=cv2.imread(str(path_img))
            if img is None: raise OSError(f'Cannot read {path_img}')
            b,s=yolox.detect(model,yolox.prepare(img,device))
            records[g].extend(match(b.cpu().numpy(),s.cpu().numpy(),gt))
            counts[g]+=len(gt); images[g]+=1
            if i%100==0 or i==len(data): print(f'{name}: {i}/{len(data)}',flush=True)
        group={g:metrics(records[g],counts[g],images[g],a.confidence) for g in records}
        group['all']=metrics(records['day']+records['night'],sum(counts.values()),sum(images.values()),a.confidence)
        for g,m in group.items():
            rows.append(dict(model=name,group=g,**m)); print(name,g,m,flush=True)
        for metric in ('precision','recall','fnr','ap50','fppi'):
            day=group['day'][metric]; night=group['night'][metric]
            gaps.append(dict(model=name,metric=metric,day=day,night=night,night_minus_day=night-day,absolute_gap=abs(night-day)))
        del model
    a.out_dir.mkdir(parents=True,exist_ok=True)
    write(a.out_dir/'group_metrics.csv',rows); write(a.out_dir/'fairness_gaps.csv',gaps)
    print(f'Results saved to {a.out_dir}')

if __name__=='__main__': main()
