"""Live ASL recognition + word builder. SPACE=space, BACKSPACE=delete, c=clear, q=quit."""
HELP = "SPACE=space  BKSP=delete  C=clear  Q=quit"
import collections, time, cv2, joblib
from hands import HandTracker, features, draw

clf, ht, cap = joblib.load("model.joblib"), HandTracker(), cv2.VideoCapture(0)
hist = collections.deque(maxlen=10)          # smoothing window
text, held, since, added = "", None, 0, False
HOLD, MIN_CONF = 1.0, 0.6

fails = 0
while True:
    ok, frame = cap.read()
    if not ok:                               # camera warming up / dropped frame: retry
        fails += 1
        if fails > 100: print("Camera not delivering frames - close other apps using it."); break
        cv2.waitKey(30); continue
    fails = 0
    frame = cv2.flip(frame, 1)
    lm = ht.find(frame)
    pred, conf = None, 0.0
    if lm:
        draw(frame, lm)
        p = clf.predict_proba([features(lm)])[0]
        hist.append(p)
        avg = sum(hist) / len(hist)
        i = avg.argmax(); pred, conf = clf.classes_[i], avg[i]
    else:
        hist.clear()
    letter = pred if pred and pred != "nothing" and conf >= MIN_CONF else None
    if letter != held:
        held, since, added = letter, time.time(), False
    elif letter and not added and time.time() - since >= HOLD:
        text += letter if len(letter) == 1 else f" {letter} "; added = True
    # UI
    if held:
        prog = min(1, (time.time() - since) / HOLD)
        cv2.rectangle(frame, (10, 60), (10 + int(200 * prog), 70), (0, 255, 0), -1)
    cv2.putText(frame, f"{pred or '-'}  {conf:.0%}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    h, w = frame.shape[:2]
    # word builder bar
    cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, text[-40:] + "_", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    # help bar
    cv2.rectangle(frame, (0, h - 75), (w, h - 50), (40, 40, 40), -1)
    cv2.putText(frame, HELP, (10, h - 57), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.imshow("SignBridge", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"): break
    elif k == 32: text += " "
    elif k in (8, 127): text = text[:-1]
    elif k == ord("c"): text = ""
