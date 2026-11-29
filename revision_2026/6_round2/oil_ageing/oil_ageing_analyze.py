import argparse, csv, glob, json, os
from ultralytics import YOLO
import torch
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='runs\\detect\\fabric_defect_yolov8n_final\\weights\\best.pt')
args = ap.parse_args()
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'oil_age')
m = YOLO(args.model)
names = m.names
dev = 0 if torch.cuda.is_available() else 'cpu'
rows = []
for d in sorted(glob.glob(os.path.join(BASE, 'stain_*'))):
    times = {r['file']: r for r in csv.DictReader(open(os.path.join(d, 'times.csv')))}
    for f, t in times.items():
        r = m.predict(os.path.join(d, f), imgsz=640, conf=0.05, device=dev, verbose=False)[0]
        boxes = [{'cls': names[int(b.cls)], 'conf': round(float(b.conf), 4)} for b in r.boxes] if r.boxes is not None else []
        oil = max([b['conf'] for b in boxes if b['cls'] == 'Oil_Stain'], default=0.0)
        top = max(boxes, key=lambda b: b['conf'], default={'cls': '', 'conf': 0.0})
        rows.append([os.path.basename(d), t['path'], t['nominal_age_s'], t['actual_age_s'], round(oil, 4), top['cls'], top['conf'], json.dumps(boxes)])
        print(rows[-1][:7])
with open(os.path.join(BASE, 'oil_ageing_detections.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['stain', 'path', 'nominal_age_s', 'actual_age_s', 'max_oil_conf', 'top_cls', 'top_conf', 'boxes_json'])
    w.writerows(rows)
print('Saved', os.path.join(BASE, 'oil_ageing_detections.csv'))
