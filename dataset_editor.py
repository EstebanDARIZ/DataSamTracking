import os
import sys
import shutil
import queue

import cv2
import numpy as np
from datetime import datetime

import tkinter as tk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, Slider
import matplotlib.gridspec as gridspec



from config import NEW_BOX_MIN, CLASS_NAMES, _PALETTE_BGR

from utils import palette_rgb, ask_class_id, yolo_to_xyxy, xyxy_to_yolo, read_labels, write_labels, select_bboxes_for_sam, ask_sam_config, get_handle, apply_handle_drag
from utils import ask_box_attrs, SCOPE_FRAME, SCOPE_FORWARD, SCOPE_TRACK
from mot_store import MOTSequence, DEFAULT_CONF, DEFAULT_VIS
from tkinter import messagebox

try:
    from sam_thread import SAMThread
except ImportError as e:  # torch / ultralytics absents : mode labellisation seule
    SAMThread = None
    print(f"[INFO] SAM3 disabled (missing dependency: {e.name}). Manual labelling only.")


# ──────────────────────────────────────────────────────────
# Classe principale : éditeur + SAM
# ──────────────────────────────────────────────────────────
class DatasetEditor:
    def __init__(self, folder: str, fps: float = 10.0, video_path: str = None,
                 model: str = "sam3.pt", box_source: str = "mask",
                 imgsz: int = 644, mot_seq: str = None, mot_gt: str = None):
        self.mot        = None   # MOTSequence en mode MOT, sinon None (mode YOLO)
        self._color_by_id = False
        self.folder     = folder
        self.imgs_dir   = os.path.join(folder, "images")
        self.labels_dir = os.path.join(folder, "labels")
        self.tmp_dir    = os.path.join(folder, "_tmp")
        self.fps        = fps
        self.interval   = 1.0 / fps
        self.video_path = video_path
        self.model      = model
        self.box_source = box_source
        self.imgsz      = imgsz

        if mot_seq is not None:
            # ── Mode MOT : images img1/ + gt/gt.txt, pas de vidéo ──
            self.cap = None
            self.mot = MOTSequence(mot_seq, mot_gt)
            first = cv2.imread(self.mot.img_files[0])
            if first is None:
                print(f"[ERROR] Cannot read image: {self.mot.img_files[0]}")
                sys.exit(1)
            self.H, self.W = first.shape[:2]
            self.total_frames = len(self.mot.img_files)
            print(f"  MOT sequence: {mot_seq}  "
                  f"({self.total_frames} frames, {self.W}x{self.H})")
            print(f"  gt: {self.mot.gt_path}")
            self.mot.load(self.W, self.H)
        else:
            if not video_path or not os.path.exists(video_path):
                print(f"[ERROR] --video is required and must exist: {video_path}")
                sys.exit(1)

            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                print(f"[ERROR] Cannot open video: {video_path}")
                sys.exit(1)
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            os.makedirs(self.imgs_dir,   exist_ok=True)
            os.makedirs(self.labels_dir, exist_ok=True)

            print(f"  Video: {os.path.basename(video_path)}  "
                  f"({self.total_frames} frames, {self.W}x{self.H})")

        # État éditeur
        self.idx             = 0
        self.playing         = False
        self.labels          = []
        self.sel_bbox        = None
        self.drag_handle     = None
        self.drag_start      = None
        self.drag_orig       = None
        self.new_box_start   = None
        self._last_mouse_pos = None
        self._timer          = None
        self._hide_boxes     = False
        self._drag_bg        = None   # fond mis en cache pour le blit drag
        self._drag_rect      = None   # patch animé pendant le drag
        self._zoom_xlim      = None   # limites zoom conservées entre frames
        self._zoom_ylim      = None
        self._ctrl_pressed   = False
        self._draw_mode      = False  # True = dessin bbox, False = pan
        self._draw_class     = None   # classe pré-sélectionnée (None = demander)
        self._erase_mode     = False  # True = clic gauche supprime la bbox
        self._pan_start      = None   # (mx, my) en data coords au début du pan
        self._pan_xlim0      = None
        self._pan_ylim0      = None
        self._undo_stack     = []     # historique labels par frame (max 20)

        # État SAM
        self._sam_thread         = None
        self._sam_running        = False
        self._sam_live_win       = None
        self._merge_mode         = "merge"
        self._poll_timer         = None
        self._sam_class_ids      = []
        self._sam_total_frames   = 0
        self._sam_lost_thr       = 15
        self._sam_conf           = 0.35
        self._sam_segment_count  = 0

        # Dernières live_labels SAM (pour affichage fenêtre principale)
        self._sam_live_labels  = []
        self._sam_detected     = []
        self._sam_lost         = []
        self._sam_global_idx   = 0

        self._build_ui()
        self._load_frame(0)

    def _read_video_frame(self, idx: int) -> np.ndarray | None:
        """Lit la frame idx depuis la vidéo source (ou img1/ en mode MOT)."""
        if self.mot is not None:
            return cv2.imread(self.mot.img_files[idx])
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        return frame if ok else None

    def _commit_mot(self):
        """Réécrit le gt et met à jour les marqueurs d'événements d'ID."""
        self.mot.save()
        self._refresh_id_events()

    def _save_current_annotation(self):
        """Sauvegarde image+label si des bboxes existent, sinon supprime les fichiers.
        En mode MOT : met à jour la frame dans le gt et réécrit gt.txt."""
        if self.mot is not None:
            self.mot.set(self.idx, self.labels)
            self._commit_mot()
            return
        if self.labels:
            os.makedirs(self.imgs_dir,   exist_ok=True)
            os.makedirs(self.labels_dir, exist_ok=True)
            if not os.path.exists(self.current_img_path):
                cv2.imwrite(self.current_img_path, self._current_img_bgr)
            write_labels(self.current_label_path, self.labels)
        else:
            for p in (self.current_label_path, self.current_img_path):
                if os.path.exists(p):
                    os.remove(p)

    # ── Construction UI ───────────────────────────────────
    def _build_ui(self):
        plt.rcParams.update({
            "figure.facecolor": "#0d1117",
            "axes.facecolor":   "#0d1117",
            "text.color":       "#c9d1d9",
            "axes.edgecolor":   "#30363d",
        })

        self.fig = plt.figure(figsize=(15, 8.5))
        self.fig.canvas.manager.set_window_title(
            f"Dataset Editor - MOT: {self.mot.gt_path}" if self.mot is not None
            else "Dataset Editor + SAM3 - YOLO Label Viewer")
        self.fig.patch.set_facecolor("#0d1117")

        if self.mot is not None:
            # Image / timeline des pistes / slider / espace boutons
            gs = gridspec.GridSpec(
                4, 1,
                height_ratios=[0.64, 0.28, 0.035, 0.045],
                hspace=0.08,
                figure=self.fig
            )
        else:
            gs = gridspec.GridSpec(
                3, 1,
                height_ratios=[0.905, 0.045, 0.05],
                hspace=0.06,
                figure=self.fig
            )

        self.ax = self.fig.add_subplot(gs[0])
        self.ax.axis("off")

        # Timeline des pistes (mode MOT)
        self.ax_tl          = None
        self._sel_track     = None   # ID de piste sélectionné
        self._tl_rows       = []     # IDs dans l'ordre des lignes
        self._tl_row0       = 0      # 1re ligne visible (défilement)
        self._tl_scrub      = False  # glisser la tête de lecture
        self._tl_playhead   = None
        self._tl_xlim       = None   # zoom horizontal (None = séquence entière)
        self._tl_view_patch = None   # fenêtre zoomée affichée sur la barre de progression
        if self.mot is not None:
            self.ax_tl = self.fig.add_subplot(gs[1])
        self._gs = gs
        self._split_drag  = False   # glisser le séparateur vidéo / timeline
        self._split_hover = False

        # Slider
        ax_slider = self.fig.add_subplot(gs[2] if self.mot is not None else gs[1])
        ax_slider.set_facecolor("#161b22")
        self.slider = Slider(
            ax_slider, "", 0, max(self.total_frames - 1, 1),
            valinit=0, valstep=1, color="#238636",
        )
        self.slider.label.set_color("#8b949e")
        self.slider.valtext.set_color("#00ff88")
        self.slider.on_changed(self._on_slider)
        self.ax_slider   = ax_slider
        self._id_events  = {}     # idx -> (ids qui apparaissent, ids qui disparaissent)
        self._event_artists = []
        if self.mot is not None:
            self._refresh_id_events()

        # Boutons
        fig_left  = self.fig.subplotpars.left
        fig_right = self.fig.subplotpars.right
        fig_w     = fig_right - fig_left

        nav_btns = [
            ("-100",  "#1f2937", self._btn_m100),
            ("-10",   "#1f2937", self._btn_m10),
            ("-1",    "#1f2937", self._btn_m1),
            ("Pause", "#0d4f3c", self._btn_play),
            ("+1",    "#1f2937", self._btn_p1),
            ("+10",   "#1f2937", self._btn_p10),
            ("+100",  "#1f2937", self._btn_p100),
            ("Delete","#4a1010", self._btn_delete),
            ("SAM",   "#1a3a5c", self._btn_launch_sam),
            ("Stop",  "#4a2800", self._btn_stop_sam),
        ]
        if self.mot is not None:
            # Pas de SAM en mode MOT : boutons de navigation entre événements d'ID
            nav_btns[-2:] = [
                ("< ID event", "#1a3a5c", lambda _: self._goto_id_event(-1)),
                ("ID event >", "#1a3a5c", lambda _: self._goto_id_event(+1)),
                ("Edit track", "#3a2a5c", lambda _: self._edit_selected_box()),
                ("Renumber IDs", "#5c3a1a", lambda _: self._renumber_ids()),
            ]

        self._buttons = {}
        n_btns = len(nav_btns)
        margin = 0.008
        bw = (1.0 - margin * (n_btns + 1)) / n_btns

        for k, (label, color, cb) in enumerate(nav_btns):
            bx = margin + k * (bw + margin)
            ax_b = self.fig.add_axes([
                fig_left + bx * fig_w,
                0.005,
                bw * fig_w,
                0.034,
            ])
            btn = Button(ax_b, label, color=color, hovercolor="#2d333b")
            btn.label.set_color("#c9d1d9")
            btn.label.set_fontsize(8)
            btn.label.set_fontfamily("monospace")
            btn.on_clicked(cb)
            self._buttons[label] = btn

        # Toggle merge/replace (texte cliquable)
        self._merge_text = self.fig.text(
            fig_left + 0.78 * fig_w + 0.005,
            0.052,
            "SAM mode:  [Merge]  Replace",
            ha="left", va="center",
            color="#8b949e", fontsize=8, fontfamily="monospace",
            picker=True
        )
        self.fig.canvas.mpl_connect("pick_event", self._on_pick_merge)
        if self.mot is not None:
            self._merge_text.set_visible(False)

        # Connexions événements
        self.fig.canvas.mpl_connect("key_press_event",      self._on_key)
        self.fig.canvas.mpl_connect("key_release_event",    self._on_key_release)
        self.fig.canvas.mpl_connect("button_press_event",   self._on_mouse_press)
        self.fig.canvas.mpl_connect("motion_notify_event",  self._on_mouse_move)
        self.fig.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.fig.canvas.mpl_connect("scroll_event",         self._on_scroll)

        self._status = self.fig.text(
            0.5, 0.980, "", ha="center", va="top",
            color="#c9d1d9", fontsize=9, fontfamily="monospace",
            bbox=dict(facecolor="#161b22", alpha=0.0, pad=0, linewidth=0),
        )

        self.fig.subplots_adjust(
            left=0.06 if self.mot is not None else 0.02,
            right=0.98, top=0.935, bottom=0.055
        )

        if self.mot is not None:
            # Séparateur déplaçable entre la vidéo et la timeline
            from matplotlib.lines import Line2D
            self._split_line = Line2D([0, 1], [0, 0], transform=self.fig.transFigure,
                                      color="#30363d", linewidth=3,
                                      solid_capstyle="butt")
            self.fig.add_artist(self._split_line)
            self._place_split_line()
            self.fig.canvas.mpl_connect("resize_event",
                                        lambda e: self._refresh_timeline())

    # ── Toggle merge/replace ──────────────────────────────
    def _on_pick_merge(self, event):
        self._merge_mode = "replace" if self._merge_mode == "merge" else "merge"
        self._refresh_merge_label()

    def _refresh_merge_label(self):
        if self._merge_mode == "merge":
            txt = "SAM mode:  [Merge]  Replace"
        else:
            txt = "SAM mode:   Merge  [Replace]"
        self._merge_text.set_text(txt)
        self.fig.canvas.draw_idle()

    # ── Chargement frame ──────────────────────────────────
    def _load_frame(self, idx: int):
        self.idx = max(0, min(idx, self.total_frames - 1))
        if self.mot is not None:
            frame_name = f"MOT frame {self.mot.frame_id(self.idx)}"
            self.labels   = self.mot.get(self.idx)
            # La piste sélectionnée dans la timeline reste sélectionnée sur l'image
            self.sel_bbox = next((i for i, lb in enumerate(self.labels)
                                  if lb[5] == self._sel_track), None) \
                if self._sel_track is not None else None
            # undo global en mode MOT (les changements d'ID touchent plusieurs frames)
        else:
            frame_name = f"frame_{self.idx:06d}"
            self.current_img_path   = os.path.join(self.imgs_dir,   frame_name + ".jpg")
            self.current_label_path = os.path.join(self.labels_dir, frame_name + ".txt")
            self.labels      = read_labels(self.current_label_path)
            self.sel_bbox    = None
            self._undo_stack = []

        img_bgr = self._read_video_frame(self.idx)
        if img_bgr is None:
            placeholder = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            placeholder[:, :] = (30, 30, 80)
            cv2.putText(placeholder, f"Unreadable frame: {self.idx}",
                        (self.W//2 - 160, self.H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2)
            self._current_img_bgr = placeholder
            self._update_display()
            self._status.set_color("#ff4444")
            self._status.set_text(f"[ERROR] Unreadable frame: {self.idx}")
            return
        self._current_img_bgr = img_bgr

        self._update_display()
        self.slider.eventson = False
        self.slider.set_val(self.idx)
        self.slider.eventson = True
        self._update_playhead()

        if self.mot is not None:
            annotated = bool(self.labels)
            sam_info  = "  i=edit ID/class  t=color by ID/class"
            ins, outs = self._id_events.get(self.idx, ((), ()))
            if ins:
                sam_info += f"  |  NEW ID: {', '.join(map(str, ins))}"
            if outs:
                sam_info += f"  |  LAST FRAME OF ID: {', '.join(map(str, outs))}"
        else:
            annotated = os.path.exists(self.current_label_path)
            sam_info  = "  SAM running... X=stop" if self._sam_running else \
                        "  S=launch SAM3"
        self._status.set_color("#c9d1d9")
        self._status.set_text(
            f"Frame {self.idx}/{self.total_frames - 1}  |  "
            f"{frame_name}  |  "
            f"{'[annotated] ' if annotated else ''}"
            f"{len(self.labels)} bbox(s)  |  "
            f"{'PLAY' if self.playing else 'PAUSE'}"
            f"{sam_info}"
        )

    # ── Événements d'ID (apparition / disparition) ───────
    EVT_IN_COLOR  = "#3fb9ff"
    EVT_OUT_COLOR = "#ff5050"

    def _refresh_id_events(self):
        """Recalcule les frames où un ID apparaît / disparaît et les marque
        sur la barre de progression (bleu en bas = apparition, rouge en haut =
        dernière frame). Les bords de séquence (1re / dernière frame) sont ignorés."""
        n = self.total_frames
        present = [{lb[5] for lb in self.mot.boxes.get(self.mot.frame_id(i), ())}
                   for i in range(n)]
        events = {}
        for i in range(n):
            ins  = sorted(present[i] - present[i - 1]) if i > 0     else []
            outs = sorted(present[i] - present[i + 1]) if i < n - 1 else []
            if ins or outs:
                events[i] = (ins, outs)
        self._id_events = events
        self._refresh_timeline()

        for a in self._event_artists:
            a.remove()
        self._event_artists = []
        tr = self.ax_slider.get_xaxis_transform()   # x en frames, y en [0, 1]
        x_in  = [i for i, (ins, _)  in events.items() if ins]
        x_out = [i for i, (_, outs) in events.items() if outs]
        if x_in:
            self._event_artists.append(self.ax_slider.vlines(
                x_in, 0.0, 0.5, transform=tr, colors=self.EVT_IN_COLOR,
                linewidth=1.2, zorder=5))
        if x_out:
            self._event_artists.append(self.ax_slider.vlines(
                x_out, 0.5, 1.0, transform=tr, colors=self.EVT_OUT_COLOR,
                linewidth=1.2, zorder=5))
        self.fig.canvas.draw_idle()

    # ── Timeline des pistes (style logiciel de montage) ───
    TL_ROW_PX = 17   # hauteur mini d'une ligne de piste (pixels)

    def _tl_nrows(self) -> int:
        """Nombre de lignes visibles, selon la hauteur actuelle de la timeline."""
        if self.ax_tl is None:
            return 12
        h_px = self.ax_tl.get_position().height * self.fig.bbox.height
        return max(2, int(h_px / self.TL_ROW_PX))

    # ── Séparateur vidéo / timeline ───────────────────────
    SPLIT_MIN_TL  = 0.06   # hauteur mini de la timeline (fraction de la figure)
    SPLIT_MIN_IMG = 0.15   # hauteur mini de la vidéo

    def _split_gap(self):
        """(y_bas, y_haut) en fraction de figure de l'espace entre timeline et vidéo."""
        y_low  = self._gs[1].get_position(self.fig).y1
        y_high = self._gs[0].get_position(self.fig).y0
        return y_low, y_high

    def _place_split_line(self):
        y_low, y_high = self._split_gap()
        sp = self.fig.subplotpars
        y = y_high - 0.004
        self._split_line.set_data([sp.left, sp.right], [y, y])

    def _in_splitter(self, event) -> bool:
        if self.ax_tl is None or event.y is None:
            return False
        y = event.y / self.fig.bbox.height
        y_low, y_high = self._split_gap()
        tol = 0.006   # quelques pixels de tolérance autour de l'espace
        return y_low - tol <= y <= y_high + tol

    def _set_split_hover(self, on: bool):
        if on == self._split_hover:
            return
        self._split_hover = on
        self._split_line.set_color("#58a6ff" if on else "#30363d")
        try:
            self.fig.canvas.get_tk_widget().config(
                cursor="sb_v_double_arrow" if on else "")
        except Exception:
            pass
        if not on:
            self._set_cursor()
        self.fig.canvas.draw_idle()

    def _move_split(self, event):
        """Déplace le séparateur : redistribue la hauteur vidéo / timeline."""
        if event.y is None:
            return
        y = event.y / self.fig.bbox.height
        ratios = list(self._gs.get_height_ratios())
        total = ratios[0] + ratios[1]
        # Bas de la timeline et haut de la vidéo (fixes pendant le déplacement)
        bottom = self._gs[1].get_position(self.fig).y0
        top    = self._gs[0].get_position(self.fig).y1
        span   = top - bottom
        if span <= 0:
            return
        frac_tl = (y - bottom) / span           # part de la timeline
        frac_tl = max(self.SPLIT_MIN_TL / span,
                      min(frac_tl, 1 - self.SPLIT_MIN_IMG / span))
        ratios[1] = total * frac_tl
        ratios[0] = total - ratios[1]
        self._gs.set_height_ratios(ratios)
        for a in self.fig.axes:
            ss = a.get_subplotspec() if hasattr(a, "get_subplotspec") else None
            if ss is not None and ss.get_gridspec() is self._gs:
                a.set_position(ss.get_position(self.fig))
        self._place_split_line()
        self.fig.canvas.draw_idle()

    def _track_segments(self):
        """{id: {"runs": [(idx_debut, longueur)], "cls": classe majoritaire,
        "first": idx}} sur les frames de img1/."""
        n = self.total_frames
        idx_of = {fid: i for i, fid in enumerate(self.mot.frame_ids)}
        frames_by_id, cls_count = {}, {}
        for fid, lbs in self.mot.boxes.items():
            i = idx_of.get(fid)
            if i is None:
                continue
            for lb in lbs:
                frames_by_id.setdefault(lb[5], []).append(i)
                c = cls_count.setdefault(lb[5], {})
                c[int(lb[0])] = c.get(int(lb[0]), 0) + 1
        tracks = {}
        for tid, idxs in frames_by_id.items():
            idxs.sort()
            runs, start, prev = [], idxs[0], idxs[0]
            for i in idxs[1:]:
                if i != prev + 1:
                    runs.append((start, prev - start + 1))
                    start = i
                prev = i
            runs.append((start, prev - start + 1))
            cls = max(cls_count[tid], key=cls_count[tid].get)
            tracks[tid] = {"runs": runs, "cls": cls, "first": idxs[0]}
        return tracks

    def _refresh_timeline(self):
        if self.ax_tl is None:
            return
        ax = self.ax_tl
        ax.clear()
        ax.set_facecolor("#0d1117")
        tracks = self._track_segments()
        # Lignes triées par ordre d'apparition (puis par ID)
        self._tl_rows = sorted(tracks, key=lambda t: (tracks[t]["first"], t))
        self._tl_tracks = tracks
        n_rows = len(self._tl_rows)
        if self._sel_track is not None and self._sel_track not in tracks:
            self._sel_track = None

        for r, tid in enumerate(self._tl_rows):
            tr = tracks[tid]
            color = palette_rgb(tid) if self._color_by_id else palette_rgb(tr["cls"])
            sel = tid == self._sel_track
            if sel:
                ax.axhspan(r - 0.5, r + 0.5, color="#30363d", zorder=0)
            ax.broken_barh(tr["runs"], (r - 0.32, 0.64),
                           facecolors=(*color, 0.95 if sel else 0.75),
                           edgecolors="white" if sel else (*color, 1.0),
                           linewidth=1.5 if sel else 0.5, zorder=2)
            # Marqueurs début / fin de chaque segment
            for s, ln in tr["runs"]:
                ax.plot([s], [r], marker="|", ms=9, color="#3fb9ff", zorder=3)
                ax.plot([s + ln - 1], [r], marker="|", ms=9, color="#ff5050", zorder=3)

        ax.set_xlim(*self._tl_view())
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([f"ID {t}" for t in self._tl_rows],
                           fontsize=7, fontfamily="monospace")
        # Après set_yticks (qui élargit les limites pour inclure toutes les lignes)
        self._tl_row0 = max(0, min(self._tl_row0, max(0, n_rows - self._tl_nrows())))
        ax.set_ylim(self._tl_row0 + self._tl_nrows() - 0.5, self._tl_row0 - 0.5)
        for lbl, tid in zip(ax.get_yticklabels(), self._tl_rows):
            lbl.set_color("#ffffff" if tid == self._sel_track else "#8b949e")
            lbl.set_fontweight("bold" if tid == self._sel_track else "normal")
        ax.tick_params(axis="x", colors="#8b949e", labelsize=7, length=3)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.grid(axis="x", color="#21262d", linewidth=0.6, zorder=0)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        hint = ("click: select track + go to frame  |  double-click / Edit track: "
                "change ID  |  wheel: rows  |  ctrl+wheel / ctrl +/-: zoom  |  "
                "shift+wheel: pan  |  ctrl+0: full")
        if n_rows > self._tl_nrows():
            hint += f"  ({self._tl_row0 + 1}-"\
                    f"{min(n_rows, self._tl_row0 + self._tl_nrows())}/{n_rows})"
        ax.set_title(hint, fontsize=7, color="#6e7681", loc="left",
                     fontfamily="monospace", pad=2)
        self._tl_playhead = ax.axvline(self.idx if hasattr(self, "idx") else 0,
                                       color="#f0f6fc", linewidth=1.2, zorder=4)
        self.fig.canvas.draw_idle()

    def _tl_hit(self, event):
        """(frame_idx, track_id ou None) sous le curseur dans la timeline."""
        if event.xdata is None or event.ydata is None:
            return None, None
        x = int(round(event.xdata))
        x = max(0, min(x, self.total_frames - 1))
        r = int(round(event.ydata))
        # Un clic n'importe où sur la ligne (même entre deux segments) la sélectionne
        tid = None
        if 0 <= r < len(self._tl_rows) and abs(event.ydata - r) <= 0.4:
            tid = self._tl_rows[r]
        return x, tid

    def _tl_select(self, tid):
        self._sel_track = tid
        # Garder la ligne visible
        if tid is not None and tid in self._tl_rows:
            r = self._tl_rows.index(tid)
            if r < self._tl_row0:
                self._tl_row0 = r
            elif r >= self._tl_row0 + self._tl_nrows():
                self._tl_row0 = r - self._tl_nrows() + 1
        self._refresh_timeline()

    def _tl_on_press(self, event):
        x, tid = self._tl_hit(event)
        if x is None:
            return
        if event.button == 1 and event.dblclick and tid is not None:
            self._tl_select(tid)
            self._edit_track(tid)
            return
        if event.button == 1:
            self.playing = False
            self._stop_timer()
            if tid is not None:
                self._tl_select(tid)
            else:
                self._tl_select(None)
                self._tl_scrub = True
            self._load_frame(x)

    def _tl_on_scroll(self, event):
        mods = str(getattr(event, "key", "") or "")
        if self._ctrl_pressed or "control" in mods or "ctrl" in mods:
            # ctrl + molette : zoom horizontal centré sur le curseur
            self._tl_zoom(1.4 if event.button == "up" else 1 / 1.4, event.xdata)
            return
        if "shift" in mods:
            # shift + molette : défilement horizontal
            x0, x1 = self._tl_view()
            step = (x1 - x0) * 0.15
            self._tl_set_view(x0 + (-step if event.button == "up" else step))
            return
        n_rows = len(self._tl_rows)
        if n_rows <= self._tl_nrows():
            return
        step = -1 if event.button == "up" else 1
        self._tl_row0 = max(0, min(self._tl_row0 + step,
                                   n_rows - self._tl_nrows()))
        self._refresh_timeline()

    # ── Zoom horizontal de la timeline ────────────────────
    TL_MIN_SPAN = 10   # nombre mini de frames visibles

    def _tl_full(self):
        return -0.5, self.total_frames - 0.5

    def _tl_view(self):
        return self._tl_xlim if self._tl_xlim is not None else self._tl_full()

    def _tl_set_view(self, x0, span=None):
        """Fixe la fenêtre visible [x0, x0+span] (bornée à la séquence)."""
        f0, f1 = self._tl_full()
        if span is None:
            v0, v1 = self._tl_view()
            span = v1 - v0
        span = max(min(span, f1 - f0), min(self.TL_MIN_SPAN, f1 - f0))
        x0 = max(f0, min(x0, f1 - span))
        self._tl_xlim = None if span >= f1 - f0 - 1e-9 else (x0, x0 + span)
        self._apply_tl_view()

    def _tl_zoom(self, factor, cx=None):
        """factor > 1 = zoom avant. cx = frame qui reste fixe à l'écran."""
        if self.ax_tl is None:
            return
        v0, v1 = self._tl_view()
        if cx is None:
            cx = self.idx if v0 <= self.idx <= v1 else (v0 + v1) / 2
        fx = (cx - v0) / (v1 - v0)
        span = (v1 - v0) / factor
        self._tl_set_view(cx - fx * span, span)

    def _apply_tl_view(self):
        if self.ax_tl is None:
            return
        x0, x1 = self._tl_view()
        self.ax_tl.set_xlim(x0, x1)
        # Fenêtre visible rappelée sur la barre de progression
        if self._tl_view_patch is not None:
            self._tl_view_patch.remove()
            self._tl_view_patch = None
        if self._tl_xlim is not None:
            self._tl_view_patch = self.ax_slider.axvspan(
                x0, x1, color="#58a6ff", alpha=0.25, zorder=4)
        self.fig.canvas.draw_idle()

    def _update_playhead(self):
        if self._tl_playhead is not None:
            self._tl_playhead.set_xdata([self.idx, self.idx])
            # Zoomé : la vue suit la tête de lecture si elle sort de l'écran
            if self._tl_xlim is not None and not self._tl_scrub:
                x0, x1 = self._tl_xlim
                if not (x0 <= self.idx <= x1):
                    span = x1 - x0
                    self._tl_set_view(self.idx - span / 2, span)

    def _goto_id_event(self, direction: int):
        if self.mot is None:
            return
        idxs = sorted(self._id_events)
        if direction > 0:
            target = next((i for i in idxs if i > self.idx), None)
        else:
            target = next((i for i in reversed(idxs) if i < self.idx), None)
        if target is None:
            print("  [evt] No more ID event in this direction.")
            return
        self.playing = False
        self._stop_timer()
        self._load_frame(target)

    def _box_color(self, lb):
        if self._color_by_id and self.mot is not None:
            return palette_rgb(lb[5])
        return palette_rgb(int(lb[0]))

    def _draw_box_tag(self, lb, x1, y1, color):
        """Étiquette 'id N · classe' au-dessus de la boîte (mode MOT)."""
        if self.mot is None:
            return
        name = CLASS_NAMES.get(int(lb[0]), f"cls {int(lb[0])}")
        self.ax.text(x1, y1 - 2, f"{lb[5]} · {name}",
                     ha="left", va="bottom", fontsize=7, color="white",
                     fontfamily="monospace", clip_on=True,
                     bbox=dict(facecolor=color, alpha=0.75, pad=1, linewidth=0))

    def _update_display(self):
        # Boîte sélectionnée sur l'image -> piste sélectionnée dans la timeline
        if self.ax_tl is not None and self.sel_bbox is not None \
                and self.sel_bbox < len(self.labels) \
                and self.labels[self.sel_bbox][5] != self._sel_track:
            self._tl_select(self.labels[self.sel_bbox][5])
        img_rgb = cv2.cvtColor(self._current_img_bgr, cv2.COLOR_BGR2RGB)
        self.ax.clear()
        self.ax.axis("off")
        self.ax.imshow(img_rgb, aspect="equal")
        if self._zoom_xlim is not None:
            self.ax.set_xlim(self._zoom_xlim)
            self.ax.set_ylim(self._zoom_ylim)
    
        if not self._hide_boxes:  # ← toute la partie boxes dans ce if
            for i, lb in enumerate(self.labels):
                x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                               self.W, self.H)
                color = self._box_color(lb)
                self._draw_box_tag(lb, x1, y1, color)
                lw = 2.5 if i == self.sel_bbox else 1.5
                ls = "-"  if i == self.sel_bbox else "--"
    
                self.ax.add_patch(mpatches.Rectangle(
                    (x1, y1), x2-x1, y2-y1,
                    linewidth=lw, edgecolor=color,
                    facecolor=(*color, 0.08), linestyle=ls
                ))
                if i == self.sel_bbox:
                    cx = (x1+x2)/2; cy = (y1+y2)/2
                    for hx, hy in [(x1,y1),(x2,y1),(x1,y2),(x2,y2),
                                    (cx,y1),(cx,y2),(x1,cy),(x2,cy)]:
                        self.ax.plot(hx, hy, "o", ms=5, color="white",
                                     markerfacecolor=color, markeredgewidth=1)
    
            # Légende couleurs en bas à gauche
            present_cls = sorted({int(lb[0]) for lb in self.labels})
            if present_cls and not self._color_by_id:
                legend_handles = [
                    mpatches.Patch(
                        facecolor=palette_rgb(c), edgecolor="white", linewidth=0.5,
                        label=CLASS_NAMES.get(c, f"cls {c}")
                    )
                    for c in present_cls
                ]
                self.ax.legend(
                    handles=legend_handles,
                    loc="lower left",
                    fontsize=8,
                    framealpha=0.55,
                    facecolor="#0d1117",
                    edgecolor="#30363d",
                    labelcolor="white",
                    handlelength=1.2,
                    handleheight=1.0,
                    borderpad=0.5,
                    labelspacing=0.3,
                )

            if self._sam_running:
                self._status.set_text(
                    "SAM3 RUNNING  —  press X or Stop button to stop"
                )
                self._status.set_color("#ff8c00")

        else:
            # Petit indicateur discret en bas à gauche
            self.ax.text(
                8, self.H - 8, "raw image  [r]",
                ha="left", va="bottom", fontsize=8,
                color="white", fontfamily="monospace",
                bbox=dict(facecolor="#0d1117", alpha=0.55, pad=2, linewidth=0)
            )

        # Indicateur mode gomme
        if self._erase_mode:
            self.ax.text(
                self.W - 8, self.H - 8, "ERASE  [k]",
                ha="right", va="bottom", fontsize=9,
                color="#ff4444", fontfamily="monospace",
                bbox=dict(facecolor="#0d1117", alpha=0.65, pad=3, linewidth=0)
            )

        # Rectangle temporaire + crosshair en mode draw
        if not self.playing and self._draw_mode \
                and self._last_mouse_pos is not None:
            mx, my = self._last_mouse_pos
            if self.new_box_start is not None:
                sx, sy = self.new_box_start
                x1t, y1t = min(sx, mx), min(sy, my)
                x2t, y2t = max(sx, mx), max(sy, my)
                self.ax.add_patch(mpatches.Rectangle(
                    (x1t, y1t), x2t - x1t, y2t - y1t,
                    linewidth=2, edgecolor=(0.0, 1.0, 0.5),
                    facecolor=(0.0, 1.0, 0.5, 0.1), linestyle="-"
                ))
            self.ax.axhline(my, color="white", lw=0.6, ls="--", alpha=0.45)
            self.ax.axvline(mx, color="white", lw=0.6, ls="--", alpha=0.45)

        self.fig.canvas.draw_idle()

    def _update_display_sam(self, img_bgr: np.ndarray, global_idx: int,
                             detected: list, lost: list,
                             live_labels: list):
        """
        Met à jour l'affichage matplotlib pendant le tracking SAM.
        Les boxes sont dessinées directement sur le pixel buffer (cv2),
        ce qui évite tout problème de système de coordonnées matplotlib.
        """
        H_disp, W_disp = img_bgr.shape[:2]

        vis = img_bgr.copy()
        for lb in live_labels:
            cls_id = int(lb[0])
            x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                            W_disp, H_disp)
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            color_bgr = _PALETTE_BGR[cls_id % len(_PALETTE_BGR)]

            obj_i = next((i for i, cid in enumerate(self._sam_class_ids)
                          if cid == cls_id), -1)
            is_det = detected[obj_i] if 0 <= obj_i < len(detected) else True
            lo_val = lost[obj_i]     if 0 <= obj_i < len(lost)     else 0

            thickness = 2 if is_det else 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), color_bgr, thickness)

            overlay = vis.copy()
            alpha = 0.18 if is_det else 0.05
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color_bgr, -1)
            cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)

            if not is_det:
                label = f"LOST {lo_val}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                lx = x1
                ly = max(y1 - 4, th + 4)
                cv2.rectangle(vis, (lx, ly - th - 4), (lx + tw + 4, ly + 2),
                              color_bgr, -1)
                cv2.putText(vis, label, (lx + 2, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2, cv2.LINE_AA)

        img_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        self.ax.clear()
        self.ax.axis("off")
        self.ax.imshow(img_rgb, aspect="equal")

        n_det = sum(detected)
        n_tot = len(detected)

        # ── Mettre à jour le slider ──
        self.slider.eventson = False
        self.slider.set_val(global_idx)
        self.slider.eventson = True
        self.idx = global_idx

        self._status.set_text(
            f"SAM3 RUNNING  |  frame {global_idx}  |  "
            f"{n_det}/{n_tot} detected  |  "
            + "  ".join(
                f"Obj{i+1}={'OK' if det else f'LOST {lo}'}"
                for i, (det, lo) in enumerate(zip(detected, lost))
            )
            + "  |  X=stop"
        )
        self._status.set_color("#ff4444" if n_det < n_tot else "#ff8c00")

        self.fig.canvas.draw_idle()

    # ── Timer play ────────────────────────────────────────
    def _start_timer(self):
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.fig.canvas.new_timer(
            interval=int(self.interval * 1000))
        self._timer.add_callback(self._tick)
        self._timer.start()

    def _stop_timer(self):
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self):
        if not self.playing:
            self._stop_timer(); return
        if self.idx >= self.total_frames - 1:
            self.playing = False; self._stop_timer(); return
        self._load_frame(self.idx + 1)

    # ── Timer polling SAM ─────────────────────────────────
    def _start_poll_timer(self):
        if self._poll_timer is not None:
            self._poll_timer.stop()
        self._poll_timer = self.fig.canvas.new_timer(interval=80)
        self._poll_timer.add_callback(self._poll_sam_queue)
        self._poll_timer.start()

    def _stop_poll_timer(self):
        if self._poll_timer is not None:
            self._poll_timer.stop()
            self._poll_timer = None

    def _poll_sam_queue(self):
        if self._sam_thread is None:
            return
        last_frame_msg = None
        terminal_msgs = []
        try:
            while True:
                msg = self._sam_thread.result_queue.get_nowait()
                if msg["type"] == "frame":
                    last_frame_msg = msg
                else:
                    terminal_msgs.append(msg)
        except queue.Empty:
            pass
        if last_frame_msg is not None:
            self._handle_sam_msg(last_frame_msg)
        for msg in terminal_msgs:
            self._handle_sam_msg(msg)

    def _handle_sam_msg(self, msg):
        t = msg["type"]

        if t == "frame":
            live_labels = msg.get("live_labels", [])
            detected    = msg["detected"]
            lost        = msg["lost"]
            global_idx  = msg["global_idx"]

            # ── Mémoriser l'état SAM courant ──
            self._sam_live_labels = live_labels
            self._sam_detected    = detected
            self._sam_lost        = lost
            self._sam_global_idx  = global_idx
            self._current_img_bgr = msg["img_bgr"]

            # ── Mise à jour fenêtre principale matplotlib ──
            self._update_display_sam(
                msg["img_bgr"],
                global_idx,
                detected,
                lost,
                live_labels,
            )

            # ── Mise à jour fenêtre live Tkinter ──
            if self._sam_live_win is not None:
                try:
                    self._sam_live_win.show(
                        msg["img_bgr"],
                        global_idx,
                        self._sam_total_frames,
                        self._sam_class_ids,
                        detected,
                        lost,
                        self._sam_lost_thr,
                        live_labels=live_labels,
                    )
                except Exception:
                    pass

        elif t == "done":
            self._on_sam_done(
                msg["last_frame"],
                msg["stopped"],
                msg.get("reason", "termine"),
            )

        elif t == "error":
            print(f"[SAM ERREUR]\n{msg['msg']}")
            self._on_sam_done(-1, True, "error")

    def _on_sam_done(self, last_frame: int, stopped: bool, reason: str = ""):
        self._sam_running = False
        self._stop_poll_timer()

        if self._sam_live_win is not None:
            self._sam_live_win.close()
            self._sam_live_win = None

        # Réinitialiser les données live SAM
        self._sam_live_labels = []
        self._sam_detected    = []
        self._sam_lost        = []

        print(f"  [SAM] Tracking finished ({reason}). Last frame: {last_frame}")

        # Naviguer vers la dernière frame traitée
        self._load_frame(last_frame if last_frame >= 0 else self.idx)
        self._update_display()

    # ── Lancement SAM ─────────────────────────────────────
    def _launch_sam(self):
        if self.mot is not None:
            print("  [SAM] Not available in MOT mode.")
            return
        if SAMThread is None:
            print("  [SAM] Unavailable: torch/ultralytics not installed.")
            return
        if self._sam_running:
            print("  [SAM] Already running.")
            return
    
        if not self.video_path or not os.path.exists(self.video_path):
            print("  [SAM] No source video file.")
            self._show_no_video_dialog()
            return
    
        self.playing = False
        self._stop_timer()
    
        # 1) Config : nb objets + classes + nb négatifs
        cfg = ask_sam_config(
            default_n=max(1, len(self.labels)),
            default_classes=[int(lb[0]) for lb in self.labels] or [0]
        )
        if cfg is None:
            print("  [SAM] Cancelled.")
            return
        n_objects, class_ids, n_neg = cfg
        print(f"  [SAM] {n_objects} object(s), classes={class_ids}, "
              f"{n_neg} negative bbox(s)")
    
        # 2) Frame courante depuis la mémoire (déjà lue depuis la vidéo)
        frame_bgr = self._current_img_bgr
        if frame_bgr is None:
            print("  [SAM] Cannot read current frame.")
            return

        # 3) Dessiner bboxes positives puis négatives
        result = select_bboxes_for_sam(frame_bgr, class_ids, n_neg=n_neg)
        if result is None:
            print("  [SAM] Cancelled during bbox drawing.")
            return
        bboxes_pos, bboxes_neg = result

        # 4) Frame de départ = idx courant dans la vidéo
        start_frame = self.idx
        print(f"  [SAM] Starting from video frame: {start_frame}")

        if os.environ.get("DATASAM_DEBUG_ALIGN") == "1":
            dbg_dir = os.path.join(self.tmp_dir, "debug_align")
            os.makedirs(dbg_dir, exist_ok=True)
            vis = frame_bgr.copy()
            for bx in bboxes_pos:
                x0, y0, x1, y1 = (int(v) for v in bx)
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            for bx in bboxes_neg:
                x0, y0, x1, y1 = (int(v) for v in bx)
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)
            out_path = os.path.join(
                dbg_dir, f"frame{start_frame:06d}_prompt_drawn.jpg")
            cv2.imwrite(out_path, vis)
            print(f"  [SAM][debug-align] frame de prompt sauvegardee: "
                  f"{out_path}")

        # 5) Infos vidéo source (déjà connues)
        fps          = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        width        = self.W
        height       = self.H
        total_frames = self.total_frames
    
        # 6) Mémoriser pour la live window
        self._sam_class_ids     = class_ids
        self._sam_total_frames  = total_frames
        self._sam_lost_thr      = 15
        self._sam_conf          = 0.35
        self._sam_segment_count += 1
    
        # 7) Ouvrir la fenêtre live Tkinter
        self._sam_live_win = None  # fenêtre live désactivée
    
        # 8) Lancer le thread SAM
        self._sam_thread = SAMThread(
            video_path     = self.video_path,
            start_frame    = start_frame,
            fps            = fps,
            width          = width,
            height         = height,
            total_frames   = total_frames,
            bboxes         = bboxes_pos,
            neg_bboxes     = bboxes_neg,
            class_ids      = class_ids,
            conf           = 0.35,
            imgs_dir       = self.imgs_dir,
            labels_dir     = self.labels_dir,
            tmp_dir        = self.tmp_dir,
            merge_mode     = self._merge_mode,
            lost_threshold = self._sam_lost_thr,
            model          = self.model,
            box_source     = self.box_source,
            imgsz          = self.imgsz,
        )
        self._sam_running = True
        self._sam_thread.start()
        self._start_poll_timer()
    
        print(f"  [SAM] Thread started - merge_mode={self._merge_mode} "
              f"- lost_threshold={self._sam_lost_thr} "
              f"- neg_bboxes={len(bboxes_neg)}")
        self._update_display()

    def _show_no_video_dialog(self):
        top = tk.Toplevel()
        top.title("Missing video source")
        top.configure(bg="#0d1117")
        top.resizable(False, False)
        top.grab_set()
        w, h = 380, 100
        top.update_idletasks()
        sw = top.winfo_screenwidth(); sh = top.winfo_screenheight()
        top.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")
        tk.Label(top,
                 text="No source video file.\n"
                      "Restart with:  --video /path/to/video.mp4",
                 bg="#0d1117", fg="#ff6060",
                 font=("Courier", 10), justify="center").pack(pady=20)
        tk.Button(top, text="OK", command=top.destroy,
                  bg="#238636", fg="white", font=("Courier", 9),
                  relief="flat", padx=10, pady=3).pack()
        top.wait_window(top)

    def _stop_sam(self):
        if self._sam_thread is not None and self._sam_running:
            print("  [SAM] Stop requested...")
            self._sam_thread.stop()
        else:
            print("  [SAM] No tracking in progress.")

    # ── Contrôles navigation ──────────────────────────────
    def _toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            self._start_timer()
        else:
            self._stop_timer()
        self._load_frame(self.idx)

    def _go(self, delta):
        self.playing = False
        self._stop_timer()
        self._load_frame(self.idx + delta)

    # ── Callbacks boutons ─────────────────────────────────
    def _btn_m100(self, _): self._go(-100)
    def _btn_m10(self, _):  self._go(-10)
    def _btn_m1(self, _):   self._go(-1)
    def _btn_p1(self, _):   self._go(1)
    def _btn_p10(self, _):  self._go(10)
    def _btn_p100(self, _): self._go(100)
    def _btn_play(self, _): self._toggle_play()
    def _btn_delete(self, _): self._delete_current_frame()
    def _btn_launch_sam(self, _): self._launch_sam()
    def _btn_stop_sam(self, _):   self._stop_sam()

    def _set_cursor(self):
        try:
            if self._draw_mode:
                cur = "crosshair"
            elif self._erase_mode:
                cur = "X_cursor"
            else:
                cur = ""
            self.fig.canvas.get_tk_widget().config(cursor=cur)
        except Exception:
            pass

    def _pan_update(self):
        """Mise à jour rapide de la vue sans re-imshow (set_xlim/ylim seuls)."""
        if self._zoom_xlim is not None:
            self.ax.set_xlim(self._zoom_xlim)
            self.ax.set_ylim(self._zoom_ylim)
        self.fig.canvas.draw_idle()

    def _zoom(self, factor, cx=None, cy=None):
        """factor > 1 = zoom in, < 1 = zoom out. cx/cy = centre en coords image."""
        # Limites courantes (ou initiales si pas encore zoomé)
        xlim = self._zoom_xlim if self._zoom_xlim is not None else self.ax.get_xlim()
        ylim = self._zoom_ylim if self._zoom_ylim is not None else self.ax.get_ylim()

        x0, x1 = xlim
        y0, y1 = ylim  # y0 > y1 (axe inversé image)

        x_span = x1 - x0          # positif
        y_span = y0 - y1          # positif (H environ)

        if cx is None:
            cx = (x0 + x1) / 2
        if cy is None:
            cy = (y0 + y1) / 2

        new_x_span = x_span / factor
        new_y_span = y_span / factor

        # Limites min de zoom (pas plus petit que 20px de côté)
        MIN_SPAN = 20
        if new_x_span < MIN_SPAN or new_y_span < MIN_SPAN:
            return

        # Fraction de la position du curseur dans le span actuel
        fx = (cx - x0) / x_span if x_span else 0.5
        fy = (y0 - cy) / y_span if y_span else 0.5  # inversé

        new_x0 = cx - fx * new_x_span
        new_x1 = cx + (1 - fx) * new_x_span
        new_y0 = cy + fy * new_y_span       # y0 côté "bas écran" (grand)
        new_y1 = cy - (1 - fy) * new_y_span # y1 côté "haut écran" (petit)

        # Clamper à l'image — ne pas sortir des bords
        img_x0, img_x1 = -0.5, self.W - 0.5
        img_y0, img_y1 = self.H - 0.5, -0.5  # inversé

        new_x0 = max(img_x0, new_x0)
        new_x1 = min(img_x1, new_x1)
        new_y0 = min(img_y0, new_y0)
        new_y1 = max(img_y1, new_y1)

        # Zoom out max = vue complète
        if factor < 1 and (new_x1 - new_x0 >= img_x1 - img_x0) \
                       and (new_y0 - new_y1 >= img_y0 - img_y1):
            self._zoom_xlim = None
            self._zoom_ylim = None
        else:
            self._zoom_xlim = (new_x0, new_x1)
            self._zoom_ylim = (new_y0, new_y1)

        self._update_display()

    def _on_scroll(self, event):
        if self.ax_tl is not None and event.inaxes is self.ax_tl:
            self._tl_on_scroll(event)
            return
        if not self._ctrl_pressed or event.inaxes is not self.ax:
            return
        factor = 1.25 if event.button == "up" else 1 / 1.25
        self._zoom(factor, event.xdata, event.ydata)

    def _on_key_release(self, ev):
        if ev.key in ("control", "ctrl"):
            self._ctrl_pressed = False
        if ev.key == "r" and self._hide_boxes:
            self._hide_boxes = False
            self._update_display()

    # ── Clavier ───────────────────────────────────────────
    def _on_key(self, ev):
        k = ev.key
        if   k in ("control", "ctrl"): self._ctrl_pressed = True
        elif k == "ctrl+z" and not self.playing and not self._sam_running:
            self._undo()
        # ctrl + / ctrl - : zoom horizontal de la timeline (centré sur la tête
        # de lecture), ctrl 0 : séquence entière. +/- seuls zooment l'image.
        elif self.ax_tl is not None and k in (
                "ctrl++", "ctrl+=", "ctrl+plus", "ctrl+add", "ctrl+shift++",
                "ctrl+shift+="):
            self._tl_zoom(1.5)
        elif self.ax_tl is not None and k in (
                "ctrl+-", "ctrl+minus", "ctrl+subtract"):
            self._tl_zoom(1 / 1.5)
        elif self.ax_tl is not None and k in ("ctrl+0", "ctrl+à"):
            self._tl_xlim = None
            self._apply_tl_view()
        elif k == " ":        self._toggle_play()
        elif k == "left":     self._go(-1)
        elif k == "right":    self._go(1)
        elif k == "a":        self._go(-10)
        elif k == "e":        self._go(10)
        elif k == "w":        self._go(-100)
        elif k == "c":        self._go(100)
        elif k == "delete":   self._delete_current_frame()
        elif k in ("s", "S"): self._launch_sam()
        elif k in ("x", "X"): self._stop_sam()
        elif k in ("=", "+", "plus"):   self._zoom(1.25)
        elif k in ("-", "minus"):       self._zoom(1 / 1.25)
        elif k == ".":
            self._zoom_xlim = None
            self._zoom_ylim = None
            self._update_display()
        elif k in ("k", "K") and not self.playing:
            self._erase_mode = not self._erase_mode
            self._set_cursor()
            self._update_display()
        elif k == "n" and not self.playing:
            self._draw_mode  = not self._draw_mode
            self._draw_class = None
            self.new_box_start = None
            self._set_cursor()
            self._update_display()
        elif k.isdigit() and not self.playing:
            new_cls = int(k)
            if self._draw_mode and self._draw_class == new_cls:
                self._draw_mode  = False
                self._draw_class = None
            else:
                self._draw_class = new_cls
                self._draw_mode  = True
            self.new_box_start = None
            self._set_cursor()
            self._update_display()
        elif k in ("y", "Y") and not self.playing:
            self._paste_previous_labels()
        elif k in ("i", "I") and not self.playing and not self._sam_running:
            self._edit_selected_box()
        elif k in ("t", "T") and self.mot is not None:
            self._color_by_id = not self._color_by_id
            self._update_display()
        elif k == "pagedown" and self.mot is not None:
            self._goto_id_event(+1)
        elif k == "pageup" and self.mot is not None:
            self._goto_id_event(-1)
        elif k == "r" and not self.playing:
            self._hide_boxes = True
            self._update_display()
        elif k == "escape":
            if self._draw_mode or self._erase_mode:
                self._draw_mode  = False
                self._draw_class = None
                self._erase_mode = False
                self.new_box_start = None
                self._set_cursor()
                self._update_display()
            else:
                self._stop_sam()
                self._stop_timer()
                plt.close("all")

    # ── Slider ────────────────────────────────────────────
    def _on_slider(self, val):
        new_idx = int(round(val))
        if new_idx != self.idx:
            self.playing = False
            self._stop_timer()
            self._load_frame(new_idx)

    # ── Souris ────────────────────────────────────────────
    def _ax_coords(self, event):
        if event.inaxes is self.ax:
            return event.xdata, event.ydata
        if (self.drag_handle is not None or self.new_box_start is not None) \
                and event.x is not None and event.y is not None:
            try:
                inv = self.ax.transData.inverted()
                x, y = inv.transform((event.x, event.y))
                x = max(0.0, min(float(self.W-1), x))
                y = max(0.0, min(float(self.H-1), y))
                return x, y
            except Exception:
                pass
        return None

    def _start_drag_blit(self, x1, y1, x2, y2):
        """Rend l'image + bboxes statiques (sans sel_bbox), met en cache, crée le patch animé."""
        img_rgb = cv2.cvtColor(self._current_img_bgr, cv2.COLOR_BGR2RGB)
        self.ax.clear()
        self.ax.axis("off")
        self.ax.imshow(img_rgb, aspect="equal")
        if self._zoom_xlim is not None:
            self.ax.set_xlim(self._zoom_xlim)
            self.ax.set_ylim(self._zoom_ylim)

        for i, lb in enumerate(self.labels):
            if i == self.sel_bbox:
                continue
            bx1, by1, bx2, by2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4], self.W, self.H)
            color = self._box_color(lb)
            self._draw_box_tag(lb, bx1, by1, color)
            self.ax.add_patch(mpatches.Rectangle(
                (bx1, by1), bx2 - bx1, by2 - by1,
                linewidth=1.5, edgecolor=color,
                facecolor=(*color, 0.08), linestyle="--"
            ))

        self.fig.canvas.draw()
        self._drag_bg = self.fig.canvas.copy_from_bbox(self.ax.bbox)

        color = self._box_color(self.labels[self.sel_bbox])
        self._drag_rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2.5, edgecolor=color,
            facecolor=(*color, 0.15), linestyle="-",
            animated=True
        )
        self.ax.add_patch(self._drag_rect)

    def _on_mouse_press(self, event):
        if event.button == 1 and self._in_splitter(event):
            self._split_drag = True
            self._set_split_hover(True)
            return
        if self.ax_tl is not None and event.inaxes is self.ax_tl \
                and not self._sam_running:
            self._tl_on_press(event)
            return
        if self.playing:
            return
        coords = self._ax_coords(event)
        if coords is None:
            return
        mx, my = coords

        # Double-clic gauche sur une boîte : édition classe / ID
        if event.dblclick and event.button == 1 and not self._draw_mode \
                and not self._erase_mode and not self._sam_running:
            for i, lb in enumerate(self.labels):
                x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                               self.W, self.H)
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    self.sel_bbox = i
                    self._edit_selected_box()
                    return

        # Right-click: select first, delete only if already selected
        if event.button == 3:
            for i, lb in enumerate(self.labels):
                x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                               self.W, self.H)
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    if self.sel_bbox == i:
                        self._push_undo()
                        del self.labels[i]
                        self._save_current_annotation()
                        print(f"  [-] Bbox cls{int(lb[0])} deleted")
                        self.sel_bbox = None
                    else:
                        self.sel_bbox = i
                    self._update_display()
                    return
            return

        if event.button != 1:
            return

        # Erase mode: left click immediately deletes the hit bbox
        if self._erase_mode:
            for i, lb in enumerate(self.labels):
                x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                               self.W, self.H)
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    self._push_undo()
                    del self.labels[i]
                    self._save_current_annotation()
                    print(f"  [-] Bbox cls{int(lb[0])} deleted (erase mode)")
                    self.sel_bbox = None
                    self._update_display()
                    return
            return

        # In draw mode, ignore existing bboxes
        if self._draw_mode:
            self.sel_bbox = None
            self.new_box_start = (mx, my)
            self._update_display()
            return

        hit_resize = None
        hit_inside = None

        indices = list(range(len(self.labels)))
        if self.sel_bbox is not None and self.sel_bbox in indices:
            indices.remove(self.sel_bbox)
            indices = [self.sel_bbox] + indices

        for i in indices:
            lb = self.labels[i]
            x1, y1, x2, y2 = yolo_to_xyxy(lb[1], lb[2], lb[3], lb[4],
                                           self.W, self.H)
            handle = get_handle(mx, my, x1, y1, x2, y2)
            if handle is None:
                continue
            if handle == "inside":
                if hit_inside is None:
                    hit_inside = (i, x1, y1, x2, y2)
            else:
                hit_resize = (i, handle, x1, y1, x2, y2)
                break

        if hit_resize is not None:
            i, handle, x1, y1, x2, y2 = hit_resize
            self.sel_bbox    = i
            self.drag_handle = handle
            self.drag_start  = (mx, my)
            self.drag_orig   = (x1, y1, x2, y2)
            self._push_undo()
            self._start_drag_blit(x1, y1, x2, y2)
            return

        if hit_inside is not None:
            i, x1, y1, x2, y2 = hit_inside
            self.sel_bbox    = i
            self.drag_handle = "inside"
            self.drag_start  = (mx, my)
            self.drag_orig   = (x1, y1, x2, y2)
            self._push_undo()
            self._start_drag_blit(x1, y1, x2, y2)
            return

        self.sel_bbox = None
        if self._zoom_xlim is not None:
            # Pan : mémoriser position + limites actuelles
            self._pan_start = (mx, my)
            self._pan_xlim0 = self._zoom_xlim
            self._pan_ylim0 = self._zoom_ylim

    def _on_mouse_move(self, event):
        if self._split_drag:
            self._move_split(event)
            return
        if self.ax_tl is not None and self.drag_handle is None \
                and self.new_box_start is None and self._pan_start is None \
                and not self._tl_scrub:
            self._set_split_hover(self._in_splitter(event))
            if self._split_hover:
                return
        if self._tl_scrub:
            if event.inaxes is self.ax_tl and event.xdata is not None:
                x = max(0, min(int(round(event.xdata)), self.total_frames - 1))
                if x != self.idx:
                    self._load_frame(x)
            return
        if self.playing:
            return
        coords = self._ax_coords(event)
        if coords is not None:
            self._last_mouse_pos = coords
        if coords is None:
            return

        if self._pan_start is not None:
            mx, my = self._last_mouse_pos
            dx = mx - self._pan_start[0]
            dy = my - self._pan_start[1]
            x0, x1 = self._pan_xlim0
            y0, y1 = self._pan_ylim0          # y0 > y1 (inversé)
            x_span = x1 - x0
            y_span = y0 - y1                  # positif
            nx0, nx1 = x0 - dx, x1 - dx
            ny0, ny1 = y0 - dy, y1 - dy
            # Clamper aux bords de l'image
            img_x0, img_x1 = -0.5, self.W - 0.5
            img_y0, img_y1 = self.H - 0.5, -0.5
            if nx0 < img_x0:   nx0 = img_x0;  nx1 = img_x0 + x_span
            elif nx1 > img_x1: nx1 = img_x1;  nx0 = img_x1 - x_span
            if ny0 > img_y0:   ny0 = img_y0;  ny1 = img_y0 - y_span
            elif ny1 < img_y1: ny1 = img_y1;  ny0 = img_y1 + y_span
            self._zoom_xlim = (nx0, nx1)
            self._zoom_ylim = (ny0, ny1)
            self._pan_update()              # rapide : pas de re-imshow
            return

        if self.drag_handle is not None and self.drag_start is not None \
                and self._drag_bg is not None and self._drag_rect is not None:
            mx, my = self._last_mouse_pos
            dx = mx - self.drag_start[0]
            dy = my - self.drag_start[1]
            ox1, oy1, ox2, oy2 = self.drag_orig
            nx1, ny1, nx2, ny2 = apply_handle_drag(
                self.drag_handle, dx, dy, ox1, oy1, ox2, oy2, self.W, self.H)
            self._drag_rect.set_xy((nx1, ny1))
            self._drag_rect.set_width(nx2 - nx1)
            self._drag_rect.set_height(ny2 - ny1)
            self.fig.canvas.restore_region(self._drag_bg)
            self.ax.draw_artist(self._drag_rect)
            self.fig.canvas.blit(self.ax.bbox)
            return

        # Crosshair + rect temporaire gérés dans _update_display
        self._update_display()

    def _on_mouse_release(self, event):
        if self._split_drag:
            self._split_drag = False
            self._set_split_hover(self._in_splitter(event))
            self._refresh_timeline()   # nombre de lignes visibles selon la nouvelle hauteur
            return
        if self._tl_scrub:
            self._tl_scrub = False
            return
        if self.playing:
            return

        if self._pan_start is not None:
            self._pan_start = None
            self._pan_xlim0 = None
            self._pan_ylim0 = None
            self._update_display()  # redraw complet pour synchroniser l'état
            return

        if self.drag_handle is not None:
            coords = self._ax_coords(event)
            if coords is None:
                coords = self._last_mouse_pos
            if coords is not None:
                mx, my = coords
                dx = mx - self.drag_start[0]
                dy = my - self.drag_start[1]
                ox1, oy1, ox2, oy2 = self.drag_orig
                nx1, ny1, nx2, ny2 = apply_handle_drag(
                    self.drag_handle, dx, dy, ox1, oy1, ox2, oy2, self.W, self.H)
                lb = self.labels[self.sel_bbox]
                lb[1], lb[2], lb[3], lb[4] = xyxy_to_yolo(
                    nx1, ny1, nx2, ny2, self.W, self.H)
            # Nettoyer le patch animé
            if self._drag_rect is not None:
                self._drag_rect.remove()
                self._drag_rect = None
            self._drag_bg   = None
            self.drag_handle = None
            self.drag_start  = None
            self.drag_orig   = None
            self._save_current_annotation()
            print(f"  [OK] Bbox updated - frame {self.idx+1}")
            self._update_display()
            return

        if self.new_box_start is None:
            return

        sx, sy = self.new_box_start
        self.new_box_start = None

        coords = self._ax_coords(event)
        if coords is not None:
            mx, my = coords
        elif self._last_mouse_pos is not None:
            mx, my = self._last_mouse_pos
        else:
            self._update_display(); return

        x1, y1 = min(sx, mx), min(sy, my)
        x2, y2 = max(sx, mx), max(sy, my)

        if (x2 - x1) <= NEW_BOX_MIN and (y2 - y1) <= NEW_BOX_MIN:
            self._update_display(); return

        if self.mot is not None:
            default_cls = self._draw_class if self._draw_class is not None else \
                (int(self.labels[-1][0]) if self.labels else 1)
            res = ask_box_attrs(default_cls, self.mot.next_free_id(),
                                title="New bbox - ID / class")
            cls_id, new_tid = (res[0], res[1]) if res else (None, None)
            if cls_id is not None and any(lb[5] == new_tid for lb in self.labels):
                messagebox.showwarning(
                    "Duplicate ID",
                    f"ID {new_tid} already exists on this frame. Box not added.")
                cls_id = None
        else:
            cls_id = self._draw_class if self._draw_class is not None else ask_class_id(default=0)
        if cls_id is not None:
            self._push_undo()
            xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, self.W, self.H)
            if self.mot is not None:
                self.labels.append([cls_id, xc, yc, bw, bh, new_tid,
                                    DEFAULT_CONF, DEFAULT_VIS, ()])
            else:
                self.labels.append([cls_id, xc, yc, bw, bh])
            self.sel_bbox    = len(self.labels) - 1  # sélectionner immédiatement
            self._draw_mode  = False                  # retour au mode pan
            self._draw_class = None
            self._set_cursor()
            self._save_current_annotation()
            print(f"  [+] New bbox cls{cls_id} - frame {self.idx+1}")
        else:
            print("  [!] Addition cancelled.")
        self._update_display()

    
    # ── Édition classe / ID d'une boîte ───────────────────
    def _edit_selected_box(self):
        if self.sel_bbox is None or self.sel_bbox >= len(self.labels):
            if self.mot is not None and self._sel_track is not None:
                self._edit_track(self._sel_track)   # piste choisie dans la timeline
                return
            print("  [i] Select a box (or a track in the timeline) first.")
            return
        lb = self.labels[self.sel_bbox]

        if self.mot is None:
            # Mode YOLO : classe seulement, frame courante
            res = ask_box_attrs(int(lb[0]), title="Edit bbox - class")
            if res is None or res[0] == int(lb[0]):
                return
            self._push_undo()
            lb[0] = res[0]
            self._save_current_annotation()
            print(f"  [i] Class -> {res[0]}")
            self._update_display()
            return

        self._edit_track(lb[5], default_cls=int(lb[0]), default_scope=SCOPE_FRAME)

    def _edit_track(self, tid, default_cls=None, default_scope=SCOPE_TRACK):
        """Dialogue ID / classe / portée pour la piste tid (depuis l'image ou la timeline)."""
        if default_cls is None:
            info = getattr(self, "_tl_tracks", {}).get(tid)
            default_cls = info["cls"] if info else 1
        res = ask_box_attrs(default_cls, tid, show_scope=True,
                            default_scope=default_scope,
                            title=f"Edit track - ID {tid}")
        if res is None:
            return
        new_cls, new_id, scope = res
        self._apply_track_edit(tid, new_id,
                               None if new_cls == default_cls else new_cls, scope)

    def _apply_track_edit(self, old_id, new_id, new_cls, scope):
        """Change l'ID (et la classe si new_cls n'est pas None) de la piste old_id
        sur la portée scope, à partir de la frame courante."""
        if new_id == old_id and new_cls is None:
            return
        cur_fid = self.mot.frame_id(self.idx)
        self.mot.set(self.idx, self.labels)   # synchroniser la frame courante
        if scope == SCOPE_FRAME:
            rng = [cur_fid] if cur_fid in self.mot.boxes else []
        elif scope == SCOPE_FORWARD:
            rng = [f for f in self.mot.boxes if f >= cur_fid]
        else:
            rng = list(self.mot.boxes)

        def frames_with(t):
            return {f for f in rng if any(b[5] == t for b in self.mot.boxes[f])}

        old_fids = frames_with(old_id)
        if not old_fids:
            where = {SCOPE_FRAME: "on this frame",
                     SCOPE_FORWARD: "from this frame on"}.get(scope, "")
            messagebox.showinfo("Nothing to change",
                                f"Track {old_id} is not present {where}.")
            return

        swap = merge = False
        if new_id != old_id:
            new_fids = frames_with(new_id)
            merge = bool(new_fids)   # sauf si l'utilisateur choisit l'échange
            if new_fids:
                overlap = old_fids & new_fids
                if overlap:
                    # Les deux IDs coexistent : fusion impossible, échange ou rien
                    swap = messagebox.askyesno(
                        "ID already used",
                        f"ID {new_id} is already used, at the same time as ID "
                        f"{old_id} on {len(overlap)} frame(s) (first: {min(overlap)}).\n\n"
                        f"Swap IDs {old_id} <-> {new_id} on the selected range?\n"
                        f"(No = cancel)")
                    if not swap:
                        return
                    merge = False
                else:
                    ans = messagebox.askyesnocancel(
                        "ID already used",
                        f"ID {new_id} already exists (frames {min(new_fids)}-"
                        f"{max(new_fids)}) but never at the same time as ID {old_id}.\n\n"
                        f"Yes = SWAP the two IDs\n"
                        f"No = MERGE: track {old_id} becomes part of track {new_id}\n"
                        f"Cancel = do nothing")
                    if ans is None:
                        return
                    swap, merge = ans, not ans

        self._push_undo()
        n = 0
        for f in rng:
            for b in self.mot.boxes[f]:
                if b[5] == old_id:
                    b[5] = new_id
                    if new_cls is not None:
                        b[0] = new_cls
                    n += 1
                elif swap and b[5] == new_id:
                    b[5] = old_id
        if self._sel_track == old_id:
            self._sel_track = new_id
        self._commit_mot()
        self.labels = self.mot.get(self.idx)
        action = "swapped" if swap else ("merged" if merge else "")
        print(f"  [i] ID {old_id}->{new_id}"
              f"{f', class->{new_cls}' if new_cls is not None else ''} "
              f"on {n} box(es) ({scope}{', ' + action if action else ''})")
        self.sel_bbox = next((i for i, b in enumerate(self.labels)
                              if b[5] == new_id), None)
        self._tl_select(new_id)
        self._update_display()

    def _renumber_ids(self):
        """Renumérote toutes les pistes 1..N dans l'ordre d'apparition."""
        if self.mot is None:
            return
        first = {}
        for fid in sorted(self.mot.boxes):
            for b in self.mot.boxes[fid]:
                first.setdefault(b[5], fid)
        order = sorted(first, key=lambda t: (first[t], t))
        mapping = {old: new for new, old in enumerate(order, 1)}
        changed = {o: n for o, n in mapping.items() if o != n}
        if not changed:
            messagebox.showinfo("Renumber IDs",
                                "IDs are already numbered 1..N in order of appearance.")
            return
        preview = ", ".join(f"{o}->{n}" for o, n in list(changed.items())[:12])
        if len(changed) > 12:
            preview += ", ..."
        if not messagebox.askyesno(
                "Renumber IDs",
                f"Renumber all {len(order)} tracks 1..{len(order)} in order of "
                f"appearance?\n\n{len(changed)} ID(s) change: {preview}\n\n"
                f"(ctrl+z to undo)"):
            return
        self._push_undo()
        for lbs in self.mot.boxes.values():
            for b in lbs:
                b[5] = mapping[b[5]]
        if self._sel_track is not None:
            self._sel_track = mapping.get(self._sel_track)
        self._commit_mot()
        self._load_frame(self.idx)
        print(f"  [renumber] {len(changed)} ID(s) changed")

    def _push_undo(self):
        if self.mot is not None:
            self.mot.set(self.idx, self.labels)
            self._undo_stack.append((self.idx, self.mot.snapshot()))
            if len(self._undo_stack) > 20:
                self._undo_stack.pop(0)
            return
        self._undo_stack.append([list(lb) for lb in self.labels])
        if len(self._undo_stack) > 20:
            self._undo_stack.pop(0)

    def _undo(self):
        if not self._undo_stack:
            print("  [undo] Nothing to undo.")
            return
        if self.mot is not None:
            idx, snap = self._undo_stack.pop()
            self.mot.restore(snap)
            self._commit_mot()
            self._load_frame(idx)
            print(f"  [undo] Restored state before last edit (frame {idx})")
            return
        self.labels = self._undo_stack.pop()
        self.sel_bbox = None
        self._save_current_annotation()
        print(f"  [undo] Restored {len(self.labels)} bbox(s)")
        self._update_display()

    def _in_zoom_view(self, lb):
        """Retourne True si le centre de lb est dans la vue zoom courante."""
        cx_px = lb[1] * self.W
        cy_px = lb[2] * self.H
        x0, x1 = self._zoom_xlim
        y0, y1 = self._zoom_ylim  # y0 > y1 (axe inversé : y0=bas, y1=haut)
        return x0 <= cx_px <= x1 and y1 <= cy_px <= y0

    def _paste_previous_labels(self):
        """Colle les boxes de la dernière frame annotée avant la frame courante."""
        for prev_idx in range(self.idx - 1, -1, -1):
            if self.mot is not None:
                prev_labels = self.mot.get(prev_idx)
            else:
                prev_label_path = os.path.join(self.labels_dir, f"frame_{prev_idx:06d}.txt")
                prev_labels = read_labels(prev_label_path) \
                    if os.path.exists(prev_label_path) else []
            if prev_labels:
                if self._zoom_xlim is not None:
                    prev_in_view = [list(lb) for lb in prev_labels
                                    if self._in_zoom_view(lb)]
                    if not prev_in_view:
                        print(f"  [y] Aucune box dans la vue depuis frame {prev_idx}.")
                        return
                    pasted_ids = {lb[5] for lb in prev_in_view} \
                        if self.mot is not None else set()
                    keep_current = [list(lb) for lb in self.labels
                                    if not self._in_zoom_view(lb)
                                    and not (pasted_ids and lb[5] in pasted_ids)]
                    labels_to_set = keep_current + prev_in_view
                    msg = (f"  [y] {len(prev_in_view)} box(es) collée(s) depuis "
                           f"frame {prev_idx} (vue zoom)")
                else:
                    labels_to_set = [list(lb) for lb in prev_labels]
                    msg = f"  [y] {len(labels_to_set)} bbox(s) copiées depuis frame {prev_idx}"

                self._push_undo()
                self.labels = labels_to_set
                self.sel_bbox = None
                self._save_current_annotation()
                print(msg)
                self._update_display()
                return
        print("  [y] Aucune frame annotée trouvée avant la frame courante.")

    def _delete_current_frame(self):
        if self.mot is not None:
            if not self.labels:
                print(f"  [del] Nothing to delete for frame {self.idx}")
                return
            self._push_undo()
            self.labels = []
            self.sel_bbox = None
            self._save_current_annotation()
            print(f"  [del] All boxes of frame {self.idx} removed from gt (ctrl+z to undo)")
            self._update_display()
            return
        del_dir = os.path.join(self.folder, "_deleted")
        os.makedirs(del_dir, exist_ok=True)
        ts = datetime.now().strftime("%H%M%S%f")
        moved = False
        for p in (self.current_img_path, self.current_label_path):
            if os.path.exists(p):
                shutil.move(p, os.path.join(del_dir, ts + "_" + os.path.basename(p)))
                moved = True
        if moved:
            print(f"  [del] Frame {self.idx} annotation -> _deleted/")
        else:
            print(f"  [del] Nothing to delete for frame {self.idx}")
        self.labels   = []
        self.sel_bbox = None
        self._update_display()

    
    def run(self):
        plt.show(block=True)
        if self.cap is not None:
            self.cap.release()