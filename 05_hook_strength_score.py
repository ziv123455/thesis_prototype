from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import joblib
import librosa
import cv2

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "hook_model.joblib"

def audio_features(audio_path: str, sr: int = 22050) -> dict:
    """Extract lightweight audio features from a 5s mp3."""
    y, _ = librosa.load(audio_path, sr=sr, mono=True, duration=5.0)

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

def video_features(video_path: str, max_frames: int = 30) -> dict:
    """Extract lightweight visual features from a 5s mp4."""
    cap = cv2.VideoCapture(video_path)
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
        # Return NaNs (pipeline will handle/impute if needed)
        return {
            "v_brightness_mean": np.nan, "v_brightness_std": np.nan,
            "v_contrast_mean": np.nan, "v_contrast_std": np.nan,
            "v_motion_mean": np.nan, "v_motion_std": np.nan,
            "v_frames_used": 0,
        }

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

def read_transcript(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore").strip()

def interpret_score(p: float) -> str:
    """
    Soft interpretation (NOT creator-specific).
    This is just a helpful hint for the user.
    """
    if p >= 0.80:
        return "Very strong hook (globally, compared to training data)"
    if p >= 0.65:
        return "Strong hook (globally)"
    if p >= 0.50:
        return "Moderate hook strength (globally)"
    if p >= 0.35:
        return "Weak hook strength (globally)"
    return "Very weak hook (globally)"

def main():
    parser = argparse.ArgumentParser(description="Step 5: Global hook strength scoring (no creator baseline).")
    parser.add_argument("--video", required=True, help="Path to 5-second mp4 hook")
    parser.add_argument("--audio", required=True, help="Path to 5-second mp3 hook")
    parser.add_argument("--transcript", required=True, help="Path to transcript txt (first ~20 words)")
    parser.add_argument("--title", required=True, help="Title of the video")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)

    row = {
        "id": "NEW",
        "title_text": args.title,
        "transcript_text": read_transcript(args.transcript),
        "label_above_avg": 0,  # dummy, model ignores it
        **audio_features(args.audio),
        **video_features(args.video),
    }

    X = pd.DataFrame([row])
    score = float(model.predict_proba(X)[:, 1][0])

    print("\n--- Global Hook Strength Score (Step 5) ---")
    print(f"Score (0-1): {score:.4f}")
    print(f"Interpretation: {interpret_score(score)}")
    print("Note: This is NOT channel-specific. Step 6 compares against a creator baseline.\n")

if __name__ == "__main__":
    main()