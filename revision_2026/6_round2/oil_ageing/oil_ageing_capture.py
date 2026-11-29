import csv, json, os, time
from datetime import datetime
import cv2
AGES = [0, 15, 30, 60, 120, 300]
CAM = int(input('Camera number [Enter = 0; try 1 if the laptop webcam opens]: ').strip() or 0)
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'oil_age')

def grab(w, h, n_warm=8):
    cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    frame = None
    for _ in range(n_warm):
        ok, f = cap.read()
        if ok:
            frame = f
    props = {'exposure': cap.get(cv2.CAP_PROP_EXPOSURE), 'auto_exposure': cap.get(cv2.CAP_PROP_AUTO_EXPOSURE), 'fps': cap.get(cv2.CAP_PROP_FPS), 'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC))}
    cap.release()
    if frame is None:
        raise SystemExit('No frame from the camera. Check the camera number.')
    return (frame, props)
for w, h in ((1920, 1080), (640, 480)):
    f, _ = grab(w, h, 3)
    print(f'Requested {w} x {h} -> got {f.shape[1]} x {f.shape[0]}')
while True:
    s = input('\nStain number (or q to quit): ').strip()
    if s.lower() == 'q':
        break
    out = os.path.join(BASE, f'stain_{int(s):02d}')
    os.makedirs(out, exist_ok=True)
    note = input('Note (oil type, drop size, strip position; Enter to skip): ').strip()
    cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
    cap.set(3, 640)
    cap.set(4, 480)
    print('Preview open. Click the preview window and press any key when the area is ready.')
    while True:
        ok, f = cap.read()
        if ok:
            cv2.putText(f, 'Position fabric, then press any key', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.imshow('preview', f)
        if cv2.waitKey(1) != -1:
            break
    cap.release()
    cv2.destroyAllWindows()
    grab(640, 480, 3)
    input('Apply the drop and press ENTER at the moment it touches the fabric (t = 0) ...')
    t0 = time.perf_counter()
    started = datetime.now().isoformat(timespec='seconds')
    rows, props_all = ([], {})
    for age in AGES:
        while time.perf_counter() - t0 < age:
            time.sleep(0.05)
        for tag, (w, h), ext in (('hi', (1920, 1080), 'jpg'), ('lo', (640, 480), 'png')):
            t_cap = time.perf_counter() - t0
            frame, props = grab(w, h)
            name = f'{tag}_t{age:03d}.{ext}'
            if ext == 'jpg':
                cv2.imwrite(os.path.join(out, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                cv2.imwrite(os.path.join(out, name), frame)
            rows.append([tag, age, round(t_cap, 2), frame.shape[1], frame.shape[0], name])
            props_all[tag] = props
        print(f'  t = {age:3d} s captured (actual {rows[-2][2]:.1f} s / {rows[-1][2]:.1f} s)')
    with open(os.path.join(out, 'times.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['path', 'nominal_age_s', 'actual_age_s', 'width', 'height', 'file'])
        wr.writerows(rows)
    json.dump({'stain': int(s), 'note': note, 'started': started, 'camera': CAM, 'camera_properties': props_all}, open(os.path.join(out, 'meta.json'), 'w'), indent=2)
    print(f'DONE stain {s}. Saved in {out}')
print('\nAll stains saved in', BASE)
