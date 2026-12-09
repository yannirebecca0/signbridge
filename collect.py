"""Record samples: press a letter key (a-z) to toggle recording that label, '0' for 'nothing', '1' for 'ILY', q to quit."""
import csv, os, cv2
from hands import HandTracker, features, draw

OUT = "data/samples.csv"
os.makedirs("data", exist_ok=True)
cap, ht = cv2.VideoCapture(0), HandTracker()
label, counts = None, {}
with open(OUT, "a", newline="") as f:
    w = csv.writer(f)
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        lm = ht.find(frame)
        if lm:
            draw(frame, lm)
            if label:
                w.writerow([label, *features(lm)])
                counts[label] = counts.get(label, 0) + 1
        msg = f"REC {label}: {counts.get(label,0)}" if label else "press a-z / 0=nothing / 1=ILY  q=quit"
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if label else (255, 255, 255), 2)
        cv2.imshow("collect", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if k == ord("1") or k == ord("0") or ord("a") <= k <= ord("z"):
            new = "ILY" if k == ord("1") else "nothing" if k == ord("0") else chr(k).upper()
            label = None if new == label else new
print(counts)
