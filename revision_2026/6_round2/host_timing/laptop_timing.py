import argparse, csv, glob, json, os, platform, time
import numpy as np, cv2, torch
from ultralytics import YOLO
import ultralytics
ap = argparse.ArgumentParser()
ap.add_argument('--val', required=False, help='folder with the 300 validation images')
ap.add_argument('--model', default='runs\\detect\\fabric_defect_yolov8n_final\\weights\\best.pt')
ap.add_argument('--camera', type=int, default=0)
ap.add_argument('--seconds', type=float, default=60)
args = ap.parse_args()
if not args.val:
    args.val = input('Folder with the 300 validation images: ').strip().strip('"')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'laptop_timing')
os.makedirs(OUT, exist_ok=True)
info = {'platform': platform.platform(), 'cpu': platform.processor(), 'python': platform.python_version(), 'torch': torch.__version__, 'ultralytics': ultralytics.__version__, 'cuda': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'cpu_threads': torch.get_num_threads()}
try:
    import psutil
    info['ram_GB'] = round(psutil.virtual_memory().total / 1000000000.0, 1)
    info['cpu_cores'] = psutil.cpu_count(logical=False)
except Exception:
    pass
try:
    import subprocess
    info['cpu_name'] = subprocess.run(['wmic', 'cpu', 'get', 'name'], capture_output=True, text=True).stdout.split('\n')[1].strip()
except Exception:
    pass
print(info)
model = YOLO(args.model)
imgs = sorted((f for f in glob.glob(os.path.join(args.val, '*')) if f.lower().endswith(('.jpg', '.jpeg', '.png'))))
print(len(imgs), 'validation images')

def bench(device, files):
    for _ in range(20):
        model.predict(files[0], imgsz=640, device=device, verbose=False)
    pre, inf, post = ([], [], [])
    for f in files:
        s = model.predict(f, imgsz=640, device=device, verbose=False)[0].speed
        pre.append(s['preprocess'])
        inf.append(s['inference'])
        post.append(s['postprocess'])
    pre, inf, post = map(np.array, (pre, inf, post))
    tot = pre + inf + post
    r = {k: [round(float(v.mean()), 3), round(float(v.std()), 3)] for k, v in (('pre_ms', pre), ('inf_ms', inf), ('post_ms', post), ('total_ms', tot))}
    r['n'] = len(files)
    r['fps'] = round(1000 / tot.mean(), 1)
    return r
summary = {'system': info, 'static': {}}
if torch.cuda.is_available():
    summary['static']['gpu'] = bench(0, imgs)
    print('GPU:', summary['static']['gpu'])
summary['static']['cpu'] = bench('cpu', imgs[:100])
print('CPU (100 images):', summary['static']['cpu'])
dev = 0 if torch.cuda.is_available() else 'cpu'
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cam = {'exposure': cap.get(cv2.CAP_PROP_EXPOSURE), 'auto_exposure': cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), 'fps_reported': cap.get(cv2.CAP_PROP_FPS), 'width': cap.get(3), 'height': cap.get(4)}
print('Camera properties reported by the driver:', cam)
input('Part 2: put fabric under the camera and press ENTER to start the 60 s live run ...')
rows = []
t0 = time.perf_counter()
i = 0
while time.perf_counter() - t0 < args.seconds:
    a = time.perf_counter()
    ok, frame = cap.read()
    b = time.perf_counter()
    if not ok:
        break
    r = model.predict(source=frame, conf=0.6, imgsz=640, device=dev, verbose=False)[0]
    c = time.perf_counter()
    state = 'DEFECT' if r.boxes is not None and len(r.boxes) > 0 else 'OK'
    cv2.imshow('timing', r.plot())
    cv2.waitKey(1)
    d = time.perf_counter()
    rows.append([i, round((a - t0) * 1000, 3), round((b - a) * 1000, 3), round((c - b) * 1000, 3), round((d - c) * 1000, 3), r.speed['preprocess'], r.speed['inference'], r.speed['postprocess'], state])
    i += 1
cap.release()
cv2.destroyAllWindows()
with open(os.path.join(OUT, 'live_frames.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['frame', 't_ms', 'camera_wait_ms', 'model_ms', 'draw_display_ms', 'pre_ms', 'inf_ms', 'post_ms', 'state'])
    w.writerows(rows)
arr = np.array([r[1:5] for r in rows[30:]], float)
period = np.diff(arr[:, 0])
summary['live'] = {'camera_driver': cam, 'frames': len(rows), 'frame_period_ms': [round(float(period.mean()), 2), round(float(period.std()), 2), round(float(np.percentile(period, 95)), 2)], 'fps': round(1000 / period.mean(), 1), 'camera_wait_ms': [round(float(arr[:, 1].mean()), 2), round(float(arr[:, 1].std()), 2)], 'model_ms': [round(float(arr[:, 2].mean()), 2), round(float(arr[:, 2].std()), 2), round(float(np.percentile(arr[:, 2], 95)), 2)], 'draw_display_ms': [round(float(arr[:, 3].mean()), 2), round(float(arr[:, 3].std()), 2)]}
print('Live:', summary['live'])
json.dump(summary, open(os.path.join(OUT, 'timing_summary.json'), 'w'), indent=2)
print('Saved in', OUT)
