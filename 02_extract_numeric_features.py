from pathlib import Path
import pandas as pd
import numpy as np

# Audio
import librosa

# Video
import cv2

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "dataset_manifest.csv"
OUT_CSV = ROOT / "features_numeric.csv"

def safe_audio_features(path: str, sr: int = 22050) -> dict:
    try:
        y, _sr = librosa.load(path, sr=sr, mono=True, duration=5.0)
        if y.size == 0:
            raise ValueError("Empty audio")

        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        roll = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)  # (13, T)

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
        # Keep it robust: return NaNs so you can still train (or later drop)
        return {k: np.nan for k in (
            ["a_rms_mean","a_rms_std","a_zcr_mean","a_zcr_std",
             "a_cent_mean","a_cent_std","a_bw_mean","a_bw_std","a_roll_mean","a_roll_std"]
            + [f"a_mfcc{i}_mean" for i in range(1,14)]
            + [f"a_mfcc{i}_std"  for i in range(1,14)]
        )}

def safe_video_features(path: str, max_frames: int = 30) -> dict:
    """
    Lightweight video features from first ~5s clip:
    - brightness mean/std
    - contrast mean (std of pixel intensities)
    - motion intensity (mean abs diff between consecutive frames)
    """
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("Cannot open video")

        grays = []
        count = 0

        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Downsample for speed
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            grays.append(gray.astype(np.float32))
            count += 1

        cap.release()

        if len(grays) < 2:
            raise ValueError("Not enough frames")

        grays = np.stack(grays, axis=0)  # (T,H,W)

        brightness = grays.mean(axis=(1,2))         # per-frame mean
        contrast   = grays.std(axis=(1,2))          # per-frame std
        diffs = np.abs(grays[1:] - grays[:-1]).mean(axis=(1,2))  # per-step motion

        return {
            "v_brightness_mean": float(brightness.mean()),
            "v_brightness_std": float(brightness.std()),
            "v_contrast_mean": float(contrast.mean()),
            "v_contrast_std": float(contrast.std()),
            "v_motion_mean": float(diffs.mean()),
            "v_motion_std": float(diffs.std()),
            "v_frames_used": int(grays.shape[0]),
        }
    except Exception:
        return {
            "v_brightness_mean": np.nan, "v_brightness_std": np.nan,
            "v_contrast_mean": np.nan, "v_contrast_std": np.nan,
            "v_motion_mean": np.nan, "v_motion_std": np.nan,
            "v_frames_used": 0,
        }

def main():
    df = pd.read_csv(MANIFEST)

    # Keep only rows with labels
    df = df[df["parse_ok"] == 1].copy()
    df = df.dropna(subset=["label_above_avg"])

    rows = []
    for i, r in df.iterrows():
        audio_feats = safe_audio_features(r["audio_path"])
        video_feats = safe_video_features(r["video_path"])
        # Read transcript text
        try:
            transcript = Path(r["transcript_path"]).read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            transcript = ""

        rows.append({
            "id": r["id"],
            "title_text": str(r.get("raw_title", "")),
            "transcript_text": transcript,
            "label_above_avg": int(r["label_above_avg"]),
            **audio_feats,
            **video_feats,
        })

        if (len(rows) % 25) == 0:
            print(f"Processed {len(rows)}/{len(df)}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"✅ Saved features to {OUT_CSV} ({len(out)} rows)")

if __name__ == "__main__":
    main()