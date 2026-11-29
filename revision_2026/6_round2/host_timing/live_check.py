import argparse, json, time, statistics as st
import cv2, torch
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='best.pt')
ap.add_argument('--img', required=True, help='any one image from the val folder')
ap.add_argument('--camera', type=int, default=0)
a = ap.parse_args()
m = YOLO(a.model)
out = {'torch_threads': torch.get_num_threads()}

def t_predict(src, n=30):
    for _ in range(5):
        m.predict(src, conf=0.6, imgsz=640, device='cpu', verbose=False)
    ts = []
    for _ in range(n):
        s = time.perf_counter()
        m.predict(src, conf=0.6, imgsz=640, device='cpu', verbose=False)
        ts.append((time.perf_counter() - s) * 1000)
    return [round(st.mean(ts), 1), round(st.median(ts), 1)]
img = cv2.imread(a.img)
out['1_saved_image_full_size'] = t_predict(img)
out['2_saved_image_resized_640x480'] = t_predict(cv2.resize(img, (640, 480)))
print('1-2 done:', out)
cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
cap.set(3, 640)
cap.set(4, 480)
ok, frame = cap.read()
if not ok:
    raise SystemExit('Camera not found - add --camera 1')
out['3_one_camera_frame_camera_open'] = t_predict(frame.copy())

def loop(show, n=40):
    ts = []
    for i in range(n):
        s = time.perf_counter()
        ok, f = cap.read()
        r = m.predict(f, conf=0.6, imgsz=640, device='cpu', verbose=False)[0]
        if show:
            cv2.imshow('check', r.plot())
            cv2.waitKey(1)
        ts.append((time.perf_counter() - s) * 1000)
    return [round(st.mean(ts[5:]), 1), round(st.median(ts[5:]), 1)]
out['4_live_loop_no_display'] = loop(False)
out['5_live_loop_with_display'] = loop(True)
cap.release()
cv2.destroyAllWindows()
out['6_one_camera_frame_camera_closed'] = t_predict(frame.copy())
print(json.dumps(out, indent=1))
json.dump(out, open('live_check.json', 'w'), indent=1)
print('Saved live_check.json')
