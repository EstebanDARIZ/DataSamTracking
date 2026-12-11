"""
Lecture / écriture d'une séquence au format MOTChallenge (gt MOT16/17/20).

Structure attendue :
    <seq>/img1/000001.jpg ...
    <seq>/gt/gt.txt        frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility

En mémoire, une boîte est une liste compatible avec le reste de l'éditeur :
    [cls, xc, yc, w, h, track_id, conf, visibility, extra]
    - indices 0..4 : classe + bbox YOLO normalisée (comme en mode YOLO)
    - conf / visibility : chaînes recopiées telles quelles depuis le fichier
    - extra : colonnes supplémentaires éventuelles (tuple de chaînes)
"""

import os
import shutil

from utils import xyxy_to_yolo, yolo_to_xyxy

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Valeurs par défaut pour une boîte créée dans l'éditeur
DEFAULT_CONF = "1"
DEFAULT_VIS  = "1"
DEFAULT_CLS  = 1


def _fmt(v: float) -> str:
    """Écrit un entier sans décimale, sinon 2 décimales sans zéros inutiles."""
    r = round(v, 2)
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.2f}".rstrip("0").rstrip(".")


class MOTSequence:
    def __init__(self, seq_dir: str, gt_path: str | None = None):
        self.seq_dir = seq_dir
        self.img_dir = os.path.join(seq_dir, "img1")
        self.gt_path = gt_path or os.path.join(seq_dir, "gt", "gt.txt")

        if not os.path.isdir(self.img_dir):
            raise FileNotFoundError(f"Image folder not found: {self.img_dir}")

        files = sorted(f for f in os.listdir(self.img_dir)
                       if f.lower().endswith(IMG_EXTS))
        if not files:
            raise FileNotFoundError(f"No images in {self.img_dir}")
        self.img_files = [os.path.join(self.img_dir, f) for f in files]

        # Numéro de frame MOT de chaque image : nom de fichier si numérique,
        # sinon position (1-based).
        stems = [os.path.splitext(f)[0] for f in files]
        if all(s.isdigit() for s in stems):
            self.frame_ids = [int(s) for s in stems]
        else:
            self.frame_ids = list(range(1, len(files) + 1))

        self.W = self.H = None   # renseignés par l'éditeur après lecture d'une image
        self.boxes: dict[int, list] = {}
        self.sort_by_id = False  # ordre des lignes du fichier : (id, frame) ou (frame, id)

    # ── Lecture ───────────────────────────────────────────
    def load(self, W: int, H: int):
        self.W, self.H = W, H
        self.boxes = {}
        if not os.path.exists(self.gt_path):
            print(f"[INFO] {self.gt_path} not found: starting from an empty gt.")
            return
        n = 0
        keys = []
        with open(self.gt_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.replace(" ", ",").split(",") if p.strip()]
                if len(parts) < 6:
                    print(f"[WARN] gt line {line_no} ignored (less than 6 columns): {line}")
                    continue
                frame = int(float(parts[0]))
                tid   = int(float(parts[1]))
                x, y, w, h = (float(v) for v in parts[2:6])
                conf = parts[6] if len(parts) > 6 else DEFAULT_CONF
                cls  = int(float(parts[7])) if len(parts) > 7 else DEFAULT_CLS
                vis  = parts[8] if len(parts) > 8 else DEFAULT_VIS
                extra = tuple(parts[9:])
                xc, yc, bw, bh = xyxy_to_yolo(x, y, x + w, y + h, W, H)
                self.boxes.setdefault(frame, []).append(
                    [cls, xc, yc, bw, bh, tid, conf, vis, extra])
                keys.append((tid, frame))
                n += 1
        # MOT17/20 officiels : triés par id puis frame. On conserve cet ordre.
        self.sort_by_id = len(keys) > 1 and keys == sorted(keys)
        print(f"  gt: {n} boxes, {len(self.boxes)} frames, "
              f"{len(self.track_ids())} track IDs")

    # ── Accès ─────────────────────────────────────────────
    def frame_id(self, idx: int) -> int:
        return self.frame_ids[idx]

    def get(self, idx: int) -> list:
        """Copie des boîtes de la frame idx (index 0-based dans img1/)."""
        return [list(lb) for lb in self.boxes.get(self.frame_id(idx), [])]

    def set(self, idx: int, labels: list):
        fid = self.frame_id(idx)
        if labels:
            self.boxes[fid] = [list(lb) for lb in labels]
        else:
            self.boxes.pop(fid, None)

    def track_ids(self) -> set:
        return {lb[5] for lbs in self.boxes.values() for lb in lbs}

    def next_free_id(self) -> int:
        ids = self.track_ids()
        return (max(ids) + 1) if ids else 1

    def snapshot(self) -> dict:
        return {f: [list(lb) for lb in lbs] for f, lbs in self.boxes.items()}

    def restore(self, snap: dict):
        self.boxes = snap

    # ── Écriture ──────────────────────────────────────────
    def save(self):
        os.makedirs(os.path.dirname(self.gt_path) or ".", exist_ok=True)
        bak = self.gt_path + ".bak"
        if os.path.exists(self.gt_path) and not os.path.exists(bak):
            shutil.copy2(self.gt_path, bak)
            print(f"  [gt] Original backed up to {bak}")

        rows = []
        for frame, lbs in self.boxes.items():
            for lb in lbs:
                cls, xc, yc, bw, bh, tid, conf, vis, extra = lb
                x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, self.W, self.H)
                rows.append((frame, tid, [
                    str(frame), str(tid), _fmt(x1), _fmt(y1),
                    _fmt(x2 - x1), _fmt(y2 - y1), conf, str(cls), vis, *extra]))
        rows.sort(key=(lambda r: (r[1], r[0])) if self.sort_by_id
                  else (lambda r: (r[0], r[1])))

        tmp = self.gt_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for _, _, cols in rows:
                f.write(",".join(cols) + "\n")
        os.replace(tmp, self.gt_path)
