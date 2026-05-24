from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

import numpy as np
import pandas as pd
import joblib
import librosa
import cv2
from sklearn.metrics import precision_recall_curve


# -----------------------------
# Config
# -----------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "hook_model.joblib"
GLOBAL_THR_PATH = ROOT / "decision_threshold.txt"

CACHE_ROOT = ROOT / "cache_step6"  # auto-created
CACHE_HISTORY = CACHE_ROOT / "history"
CACHE_NEW = CACHE_ROOT / "new"

# Accept: "Title - 120k views"  OR  "Title - 1.6m views"  (case-insensitive)
NAME_RE = re.compile(r"^(?P<title>.+?)\s-\s(?P<views>[\d.,]+[kKmMbB]?)\sviews$", re.IGNORECASE)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


def parse_compact_number(s: str) -> float:
    s = s.strip().lower().replace(",", "")
    mult = 1.0
    if s.endswith("k"):
        mult = 1e3
        s = s[:-1]
    elif s.endswith("m"):
        mult = 1e6
        s = s[:-1]
    elif s.endswith("b"):
        mult = 1e9
        s = s[:-1]
    return float(s) * mult


def parse_title_views_from_stem(stem: str):
    """
    Returns (title, views, ok)
    ok=False if filename doesn't match expected pattern.
    """
    m = NAME_RE.match(stem)
    if not m:
        return stem, None, False
    title = m.group("title").strip()
    views = parse_compact_number(m.group("views"))
    return title, views, True


# -----------------------------
# FFmpeg helpers
# -----------------------------
def ffmpeg_ok(ffmpeg_path: str) -> bool:
    try:
        p = subprocess.run([ffmpeg_path, "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return p.returncode == 0
    except Exception:
        return False


def run_ffmpeg(cmd: list[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[:2500])


def extract_5s_video_only(ffmpeg_path: str, in_video: Path, out_mp4: Path, seconds: float = 5.0, overwrite=True):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path, "-y" if overwrite else "-n",
        "-ss", "0", "-t", str(seconds),
        "-i", str(in_video),
        "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        str(out_mp4)
    ]
    run_ffmpeg(cmd)


def extract_5s_audio_only(ffmpeg_path: str, in_video: Path, out_mp3: Path, seconds: float = 5.0, overwrite=True):
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path, "-y" if overwrite else "-n",
        "-ss", "0", "-t", str(seconds),
        "-i", str(in_video),
        "-vn",
        "-c:a", "libmp3lame", "-q:a", "4",
        str(out_mp3)
    ]
    run_ffmpeg(cmd)


def truncate_transcript(in_txt: Path, out_txt: Path, words: int = 20):
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    full = in_txt.read_text(encoding="utf-8", errors="ignore").strip()
    tokens = full.split()
    short = " ".join(tokens[:words])
    out_txt.write_text(short, encoding="utf-8")


# -----------------------------
# Feature extraction (must match training)
# -----------------------------
def audio_features(audio_path: str, sr: int = 22050) -> dict:
    try:
        y, _ = librosa.load(audio_path, sr=sr, mono=True, duration=5.0)
        if y.size == 0:
            raise ValueError("Empty audio")

        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        roll = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        feats = {
            "a_rms_mean": float(np.mean(rms)), "a_rms_std": float(np.std(rms)),
            "a_zcr_mean": float(np.mean(zcr)), "a_zcr_std": float(np.std(zcr)),
            "a_cent_mean": float(np.mean(cent)), "a_cent_std": float(np.std(cent)),
            "a_bw_mean": float(np.mean(bw)), "a_bw_std": float(np.std(bw)),
            "a_roll_mean": float(np.mean(roll)), "a_roll_std": float(np.std(roll)),
        }
        for i in range(mfcc.shape[0]):
            feats[f"a_mfcc{i+1}_mean"] = float(np.mean(mfcc[i]))
            feats[f"a_mfcc{i+1}_std"]  = float(np.std(mfcc[i]))
        return feats
    except Exception:
        feats = {
            "a_rms_mean": np.nan, "a_rms_std": np.nan,
            "a_zcr_mean": np.nan, "a_zcr_std": np.nan,
            "a_cent_mean": np.nan, "a_cent_std": np.nan,
            "a_bw_mean": np.nan, "a_bw_std": np.nan,
            "a_roll_mean": np.nan, "a_roll_std": np.nan,
        }
        for i in range(13):
            feats[f"a_mfcc{i+1}_mean"] = np.nan
            feats[f"a_mfcc{i+1}_std"] = np.nan
        return feats


def video_features(video_path: str, max_frames: int = 30) -> dict:
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Cannot open video")

        grays = []
        while len(grays) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            grays.append(gray.astype(np.float32))
        cap.release()

        if len(grays) < 2:
            raise ValueError("Not enough frames")

        g = np.stack(grays, axis=0)
        brightness = g.mean(axis=(1, 2))
        contrast = g.std(axis=(1, 2))
        diffs = np.abs(g[1:] - g[:-1]).mean(axis=(1, 2))

        return {
            "v_brightness_mean": float(brightness.mean()),
            "v_brightness_std": float(brightness.std()),
            "v_contrast_mean": float(contrast.mean()),
            "v_contrast_std": float(contrast.std()),
            "v_motion_mean": float(diffs.mean()),
            "v_motion_std": float(diffs.std()),
            "v_frames_used": int(g.shape[0]),
        }
    except Exception:
        return {
            "v_brightness_mean": np.nan, "v_brightness_std": np.nan,
            "v_contrast_mean": np.nan, "v_contrast_std": np.nan,
            "v_motion_mean": np.nan, "v_motion_std": np.nan,
            "v_frames_used": 0,
        }


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def build_row(sample_id: str, title: str, transcript_txt: Path, audio_mp3: Path, video_mp4: Path) -> dict:
    return {
        "id": sample_id,
        "title_text": title,
        "transcript_text": read_text(transcript_txt),
        "label_above_avg": 0,  # dummy
        **audio_features(str(audio_mp3)),
        **video_features(str(video_mp4)),
    }


def pick_threshold_for_precision(y_true: np.ndarray, proba: np.ndarray, target_precision: float):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    best = None
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if p >= target_precision:
            if best is None or r > best["recall"]:
                best = {"thr": float(t), "precision": float(p), "recall": float(r)}
    return best


# -----------------------------
# GUI
# -----------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Step 6 — Full Inputs → Auto Extract Hooks → Predict vs Baseline")
        self.geometry("1000x760")

        # load model
        try:
            self.model = joblib.load(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Error", f"Could not load model: {MODEL_PATH}\n\n{e}")
            raise

        self.global_thr = 0.5
        if GLOBAL_THR_PATH.exists():
            try:
                self.global_thr = float(GLOBAL_THR_PATH.read_text(encoding="utf-8").strip())
            except Exception:
                pass

        # UI state
        self.full_videos_dir = tk.StringVar(value="")
        self.full_transcripts_dir = tk.StringVar(value="")
        self.ffmpeg_path = tk.StringVar(value="ffmpeg")

        self.new_video_file = tk.StringVar(value="")
        self.new_transcript_file = tk.StringVar(value="")
        self.new_title = tk.StringVar(value="")

        self.channel_total_views = tk.StringVar(value="")
        self.channel_avg_views = tk.StringVar(value="")  # baseline

        self.use_calibration = tk.BooleanVar(value=True)
        self.target_precision = tk.StringVar(value="0.80")
        self.seconds = tk.StringVar(value="5")
        self.words = tk.StringVar(value="20")

        self._build_ui()

    def _build_ui(self):
        frm1 = tk.LabelFrame(self, text="1) Creator History Inputs (FULL files)", padx=10, pady=10)
        frm1.pack(fill="x", padx=10, pady=8)

        self._row_folder(frm1, "Full Videos Folder:", self.full_videos_dir)
        self._row_folder(frm1, "Full Transcripts Folder:", self.full_transcripts_dir)

        ff = tk.Frame(frm1)
        ff.pack(fill="x", pady=4)
        tk.Label(ff, text="FFmpeg path (ffmpeg.exe):", width=22, anchor="w").pack(side="left")
        tk.Entry(ff, textvariable=self.ffmpeg_path, width=70).pack(side="left", padx=6)
        tk.Button(ff, text="Browse", command=self._browse_ffmpeg).pack(side="left")

        opts = tk.Frame(frm1)
        opts.pack(fill="x", pady=4)
        tk.Label(opts, text="Hook seconds:", width=12, anchor="w").pack(side="left")
        tk.Entry(opts, textvariable=self.seconds, width=6).pack(side="left", padx=6)
        tk.Label(opts, text="Transcript words:", width=16, anchor="w").pack(side="left", padx=(10, 0))
        tk.Entry(opts, textvariable=self.words, width=6).pack(side="left", padx=6)

        base = tk.Frame(frm1)
        base.pack(fill="x", pady=6)
        tk.Label(base, text="Channel Total Views (optional):").grid(row=0, column=0, sticky="w")
        tk.Entry(base, textvariable=self.channel_total_views, width=20).grid(row=0, column=1, padx=10, sticky="w")
        tk.Label(base, text="Avg Views Per Video (baseline):").grid(row=0, column=2, sticky="w")
        tk.Entry(base, textvariable=self.channel_avg_views, width=20).grid(row=0, column=3, padx=10, sticky="w")

        cal = tk.Frame(frm1)
        cal.pack(fill="x", pady=4)
        tk.Checkbutton(cal, text="Calibrate threshold using history hooks (slower, higher precision)",
                       variable=self.use_calibration).grid(row=0, column=0, sticky="w")
        tk.Label(cal, text="Target precision:").grid(row=0, column=1, padx=(15, 0), sticky="e")
        tk.Entry(cal, textvariable=self.target_precision, width=6).grid(row=0, column=2, padx=6, sticky="w")
        tk.Label(cal, text=f"(global fallback threshold = {self.global_thr:.4f})").grid(row=0, column=3, sticky="w")

        frm2 = tk.LabelFrame(self, text="2) New Video to Predict (FULL files)", padx=10, pady=10)
        frm2.pack(fill="x", padx=10, pady=8)

        self._row_file(frm2, "New full video:", self.new_video_file, [("Video files", "*.mp4;*.mov;*.mkv;*.webm;*.m4v;*.avi")])
        self._row_file(frm2, "New full transcript:", self.new_transcript_file, [("Text files", "*.txt")])

        trow = tk.Frame(frm2)
        trow.pack(fill="x", pady=4)
        tk.Label(trow, text="New title (optional):", width=18, anchor="w").pack(side="left")
        tk.Entry(trow, textvariable=self.new_title, width=80).pack(side="left", padx=6)
        tk.Label(trow, text="(leave blank to parse from filename)").pack(side="left")

        tk.Button(frm2, text="Run Step 6 Prediction", command=self.run_clicked).pack(anchor="w", pady=6)

        out = tk.LabelFrame(self, text="Output", padx=10, pady=10)
        out.pack(fill="both", expand=True, padx=10, pady=8)
        self.output = ScrolledText(out, height=18)
        self.output.pack(fill="both", expand=True)

        self._log("Ready.\n"
                  "History filenames must look like: 'Title - 120k views.mp4' and matching 'Title - 120k views.txt'\n"
                  "This script will auto-extract 5s hook video/audio + first 20 transcript words in cache_step6/.\n")

    def _row_folder(self, parent, label, var):
        row = tk.Frame(parent)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, width=22, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var, width=80).pack(side="left", padx=6)
        tk.Button(row, text="Browse", command=lambda: self._browse_dir(var)).pack(side="left")

    def _row_file(self, parent, label, var, filetypes):
        row = tk.Frame(parent)
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label, width=22, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var, width=80).pack(side="left", padx=6)
        tk.Button(row, text="Browse", command=lambda: self._browse_file(var, filetypes)).pack(side="left")

    def _browse_dir(self, var):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _browse_file(self, var, filetypes):
        f = filedialog.askopenfilename(filetypes=filetypes)
        if f:
            var.set(f)

    def _browse_ffmpeg(self):
        f = filedialog.askopenfilename(filetypes=[("ffmpeg.exe", "ffmpeg.exe"), ("All files", "*.*")])
        if f:
            self.ffmpeg_path.set(f)

    def _log(self, msg: str):
        self.output.insert("end", msg + "\n")
        self.output.see("end")

    def run_clicked(self):
        threading.Thread(target=self._run_step6, daemon=True).start()

    def _run_step6(self):
        ffmpeg = self.ffmpeg_path.get().strip()
        if not ffmpeg_ok(ffmpeg):
            self._log("❌ FFmpeg not found. Set the correct ffmpeg.exe path.")
            return

        vids_dir = Path(self.full_videos_dir.get().strip())
        trans_dir = Path(self.full_transcripts_dir.get().strip())
        if not vids_dir.exists() or not trans_dir.exists():
            self._log("❌ Select valid FULL videos folder and FULL transcripts folder.")
            return

        new_vid = Path(self.new_video_file.get().strip())
        new_tr = Path(self.new_transcript_file.get().strip())
        if not new_vid.exists() or not new_tr.exists():
            self._log("❌ Select valid new full video and new transcript file.")
            return

        try:
            seconds = float(self.seconds.get())
            words = int(self.words.get())
        except ValueError:
            self._log("❌ Hook seconds and transcript words must be numbers.")
            return

        # baseline avg views
        base_str = self.channel_avg_views.get().strip()
        baseline = None
        if base_str != "":
            try:
                baseline = float(base_str.replace(",", ""))
            except ValueError:
                self._log("❌ Avg views per video must be numeric.")
                return

        # -----------------------------
        # 1) Match history video+transcript by stem
        # -----------------------------
        vfiles = [p for p in vids_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        tfiles = [p for p in trans_dir.glob("*.txt")]

        vmap = {p.stem: p for p in vfiles}
        tmap = {p.stem: p for p in tfiles}

        common = sorted(set(vmap) & set(tmap))
        if len(common) == 0:
            self._log("❌ No matching stems between full videos and transcripts folders.")
            return

        self._log(f"Matched history items: {len(common)}")

        # Parse history views for baseline suggestion / calibration
        hist_rows = []
        bad_names = 0
        for stem in common:
            title, views, ok = parse_title_views_from_stem(stem)
            if not ok or views is None:
                bad_names += 1
            hist_rows.append({"id": stem, "title": title, "views": views})

        hist = pd.DataFrame(hist_rows)
        parsed_views = hist["views"].dropna().astype(float)

        if baseline is None:
            if len(parsed_views) == 0:
                self._log("❌ Could not parse any views from filenames, and no baseline was provided.")
                self._log("Rename files to 'Title - 120k views.mp4' and matching .txt, or enter baseline manually.")
                return
            baseline = float(np.median(parsed_views))
            self.channel_avg_views.set(f"{baseline:.2f}")
            self._log(f"Baseline not provided → using median(parsed history views): {baseline:,.2f}")

        if bad_names > 0:
            self._log(f"⚠️ {bad_names} history filenames did not match 'Title - 120k views' format. Those cannot be used for calibration.")

        # -----------------------------
        # 2) Preprocess history into cache: 5s video-only, 5s audio-only, 20-word transcript
        # -----------------------------
        hist_vid_out = CACHE_HISTORY / "5 second videos"
        hist_aud_out = CACHE_HISTORY / "5 seconds audios"
        hist_tr_out = CACHE_HISTORY / "5 seconds transcripts"

        hist_vid_out.mkdir(parents=True, exist_ok=True)
        hist_aud_out.mkdir(parents=True, exist_ok=True)
        hist_tr_out.mkdir(parents=True, exist_ok=True)

        # Extract for only those with parsable views (needed for calibration labels)
        usable = hist.dropna(subset=["views"]).copy()
        usable_ids = usable["id"].tolist()

        self._log(f"Preparing cached hooks for history (usable for calibration): {len(usable_ids)}")
        for i, stem in enumerate(usable_ids, start=1):
            in_v = vmap[stem]
            in_t = tmap[stem]

            out_v = hist_vid_out / f"{stem}.mp4"
            out_a = hist_aud_out / f"{stem}.mp3"
            out_t = hist_tr_out / f"{stem}.txt"

            if not (out_v.exists() and out_a.exists() and out_t.exists()):
                try:
                    truncate_transcript(in_t, out_t, words=words)
                    extract_5s_video_only(ffmpeg, in_v, out_v, seconds=seconds, overwrite=True)
                    extract_5s_audio_only(ffmpeg, in_v, out_a, seconds=seconds, overwrite=True)
                except Exception as e:
                    self._log(f"⚠️ Failed to preprocess: {stem} -> {e}")
                    continue

            if i % 25 == 0 or i == len(usable_ids):
                self._log(f"Prepared {i}/{len(usable_ids)} history hooks")

        # -----------------------------
        # 3) Decide threshold (calibrate or global)
        # -----------------------------
        thr = self.global_thr
        if self.use_calibration.get() and len(usable_ids) >= 20:
            # Build X_hist for calibration
            X_rows = []
            y_hist = []
            for _, r in usable.iterrows():
                stem = r["id"]
                title = r["title"]
                views = float(r["views"])

                v5 = hist_vid_out / f"{stem}.mp4"
                a5 = hist_aud_out / f"{stem}.mp3"
                t20 = hist_tr_out / f"{stem}.txt"

                if not (v5.exists() and a5.exists() and t20.exists()):
                    continue

                X_rows.append(build_row(stem, title, t20, a5, v5))
                y_hist.append(1 if views > baseline else 0)

            if len(X_rows) >= 20 and (sum(y_hist) > 0):
                X_hist = pd.DataFrame(X_rows)
                proba_hist = self.model.predict_proba(X_hist)[:, 1]
                y_hist = np.array(y_hist, dtype=int)

                try:
                    target_p = float(self.target_precision.get())
                except ValueError:
                    target_p = 0.80

                choice = pick_threshold_for_precision(y_hist, proba_hist, target_p)
                if choice is not None:
                    thr = choice["thr"]
                    self._log(f"✅ Calibrated threshold: {thr:.4f} (precision={choice['precision']:.3f}, recall={choice['recall']:.3f})")
                else:
                    self._log(f"⚠️ Could not reach precision ≥ {target_p:.2f} on history. Using global threshold {thr:.4f}")
            else:
                self._log("⚠️ Not enough usable history for calibration. Using global threshold.")
        else:
            self._log(f"Using global threshold: {thr:.4f}")

        # -----------------------------
        # 4) Preprocess NEW full video into cache and predict
        # -----------------------------
        new_stem = new_vid.stem
        parsed_title, _, ok = parse_title_views_from_stem(new_stem)
        title = self.new_title.get().strip() or (parsed_title if ok else new_stem)

        new_vid_out = CACHE_NEW / "5 second videos"
        new_aud_out = CACHE_NEW / "5 seconds audios"
        new_tr_out = CACHE_NEW / "5 seconds transcripts"
        new_vid_out.mkdir(parents=True, exist_ok=True)
        new_aud_out.mkdir(parents=True, exist_ok=True)
        new_tr_out.mkdir(parents=True, exist_ok=True)

        out_v = new_vid_out / f"{new_stem}.mp4"
        out_a = new_aud_out / f"{new_stem}.mp3"
        out_t = new_tr_out / f"{new_stem}.txt"

        try:
            truncate_transcript(new_tr, out_t, words=words)
            extract_5s_video_only(ffmpeg, new_vid, out_v, seconds=seconds, overwrite=True)
            extract_5s_audio_only(ffmpeg, new_vid, out_a, seconds=seconds, overwrite=True)
        except Exception as e:
            self._log(f"❌ Failed preprocessing NEW hook: {e}")
            return

        X_new = pd.DataFrame([build_row("NEW", title, out_t, out_a, out_v)])
        score = float(self.model.predict_proba(X_new)[:, 1][0])

        decision = "LIKELY ABOVE BASELINE" if score >= thr else "LIKELY BELOW BASELINE"

        self._log("\n--- Step 6 Result ---")
        self._log(f"Baseline avg views: {baseline:,.2f}")
        if self.channel_total_views.get().strip():
            self._log(f"Channel total views (provided): {self.channel_total_views.get().strip()}")
        self._log(f"Global hook score: {score:.4f}")
        self._log(f"Threshold used: {thr:.4f}")
        self._log(f"Prediction vs creator baseline: {decision}")
        self._log(f"Cache saved to: {CACHE_ROOT}")
        self._log("---------------------\n")


if __name__ == "__main__":
    app = App()
    app.mainloop()