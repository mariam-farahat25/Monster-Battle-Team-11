"""Student 9: real webcam object-class detection samples, no raw images saved.
Run from project root: python live_accuracy_test.py --consent
Use 15 distinct physical objects (as scheduled) and 20 different poses each.
This measures expected class detection in the correct half, not bounding-box IoU
or real-world temporal tracking. One independent inference per manual sample.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2
import config
from main import open_camera
from modules.p01_object_finder import ObjectFinder


def score_sample(detections, expected, side, width):
    matching = [d for d in detections if d.class_name == expected and
                (1 if (d.bbox[0]+d.bbox[2])/2 < width/2 else 2) == side]
    return int(bool(matching)), int(len(detections) == 1 and bool(matching)), max((d.confidence for d in matching), default=0.)


def schedule():
    with open(config.GROUND_TRUTH_CSV_PATH, encoding='utf-8') as f:
        return sorted(list(csv.DictReader(f)), key=lambda r: (int(r['object_id']), int(r['position_id'])))


def run(camera_index):
    rows = schedule()
    if not rows:
        raise RuntimeError('No ground truth rows')
    finder = ObjectFinder()
    if finder.backend != 'yolo_onnx':
        raise RuntimeError('YOLO model required; mock/fallback cannot be used for real accuracy')
    cap = open_camera(camera_index)
    if cap is None:
        raise RuntimeError('Cannot open webcam. Check permissions, close other camera apps, or use --camera 1.')
    folder = Path(config.BASE_DIR) / 'reports'
    folder.mkdir(exist_ok=True)
    out = folder / ('live_samples_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
    scores = []
    counts = Counter()
    hits = Counter()
    title = 'Student 9 - Live Accuracy Test'
    fields = ['object_id','position_id','player_id','expected_class','detected_classes','correct','strict_correct','confidence']
    try:
        with out.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); f.flush()
            while len(scores) < len(rows):
                row = rows[len(scores)]
                label, side = row['class_name'], int(row['player_id'])
                ok, frame = cap.read()
                if not ok or frame is None:
                    print('Camera read failed. Saved samples remain available.')
                    break
                h,w = frame.shape[:2]
                preview = frame.copy()
                cv2.line(preview, (w//2,0), (w//2,h), (0,255,255), 2)
                lines = [f"Sample {len(scores)+1}/{len(rows)} | Object {row['object_id']}, pose {row['position_id']}",
                         f"Place one {label} on {'LEFT' if side == 1 else 'RIGHT'} half", 'SPACE: capture | Q/ESC: finish']
                for i,line in enumerate(lines):
                    cv2.putText(preview, line, (10,24+24*i), cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                cv2.imshow(title, preview)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'),27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: break
                if key != 32: continue
                finder.smoother.reset()
                detections = finder.detect(frame)
                correct, strict, conf = score_sample(detections,label,side,w)
                scores.append((correct,strict)); counts[label]+=1; hits[label]+=correct
                writer.writerow(dict(object_id=row['object_id'],position_id=row['position_id'],player_id=side,
                    expected_class=label,detected_classes='; '.join(f'{d.class_name}:{d.confidence:.3f}' for d in detections),
                    correct=correct,strict_correct=strict,confidence=f'{conf:.4f}'))
                f.flush()
                print(f"{len(scores)}/{len(rows)} | {label} | {'PASS' if correct else 'FAIL'}", flush=True)
    finally:
        cap.release(); cv2.destroyAllWindows()
    n = len(scores)
    summary = [f'Completed {n}/{len(rows)} samples', 'COMPLETE' if n==len(rows) else 'PARTIAL - not full evaluation']
    if n:
        rate = 100*sum(s[0] for s in scores)/n
        summary.extend([f'Expected class in correct half: {rate:.2f}%', f'Strict one-object success: {100*sum(s[1] for s in scores)/n:.2f}%'])
        summary.extend(f'{c}: {hits[c]}/{counts[c]}' for c in counts)
        summary.append('Class-detection target (>90%): '+('PASS' if rate>90 else 'FAIL') if n==len(rows) else 'Full target: NOT EVALUATED')
    else: summary.append('No samples collected; no accuracy available.')
    summary.append('No raw images saved. No real IoU, flicker or ID jump metric measured by this tool.')
    out.with_suffix('.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    print('\n'.join(summary)); print('Reports:',out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=None)
    parser.add_argument('--consent',action='store_true',help='Confirm everyone present consents to live capture')
    args = parser.parse_args()
    if not args.consent: parser.error('Get consent from all participants, then add --consent.')
    run(args.camera)
