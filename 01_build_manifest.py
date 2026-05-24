from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent

VIDEO_DIR = ROOT / "5 second videos"
AUDIO_DIR = ROOT / "5 seconds audios"
TRANS_DIR = ROOT / "5 seconds transcripts"

FILENAME_RE = re.compile(
    r"^(?P<title>.+?)\s-\s(?P<views>[\d.,]+[kKmMbB]?)\sviews\s-\savg\s(?P<avg>[\d.,]+)\sviews per video$"
)

def parse_compact_number(s: str) -> float:
    """Parses '1.6m', '23k', '945', '1,234.5' into a float."""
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

def list_ids(folder: Path, ext: str) -> dict[str, Path]:
    mapping = {}
    for f in sorted(folder.glob(f"*.{ext}")):
        mapping[f.stem] = f
    return mapping

def parse_from_stem(stem: str) -> dict:
    m = FILENAME_RE.match(stem)
    if not m:
        return {"parse_ok": 0, "raw_title": stem, "views": None, "channel_avg_views": None}
    title = m.group("title").strip()
    views = parse_compact_number(m.group("views"))
    avg = parse_compact_number(m.group("avg"))
    return {"parse_ok": 1, "raw_title": title, "views": views, "channel_avg_views": avg}

def main():
    if not (VIDEO_DIR.exists() and AUDIO_DIR.exists() and TRANS_DIR.exists()):
        raise FileNotFoundError("Missing one of the required folders.")

    video_map = list_ids(VIDEO_DIR, "mp4")
    audio_map = list_ids(AUDIO_DIR, "mp3")
    tran_map  = list_ids(TRANS_DIR, "txt")

    video_ids = set(video_map)
    if video_ids != set(audio_map) or video_ids != set(tran_map):
        missing_audio = video_ids - set(audio_map)
        missing_tran  = video_ids - set(tran_map)
        extra_audio = set(audio_map) - video_ids
        extra_tran  = set(tran_map) - video_ids
        print("❌ Folder mismatch:")
        if missing_audio: print("Missing audio for:", list(sorted(missing_audio))[:10])
        if missing_tran:  print("Missing transcript for:", list(sorted(missing_tran))[:10])
        if extra_audio:   print("Extra audio (no video):", list(sorted(extra_audio))[:10])
        if extra_tran:    print("Extra transcript (no video):", list(sorted(extra_tran))[:10])
        raise SystemExit(1)

    ids = sorted(video_ids)
    rows = []
    for stem in ids:
        meta = parse_from_stem(stem)
        rows.append({
            "id": stem,  # keep full stem as the unique id
            "video_path": str(video_map[stem]),
            "audio_path": str(audio_map[stem]),
            "transcript_path": str(tran_map[stem]),
            **meta
        })

    df = pd.DataFrame(rows)

    # Create label if parsing succeeded
    df["label_above_avg"] = ((df["views"] > df["channel_avg_views"]) & (df["parse_ok"] == 1)).astype(int)

    # Report parse failures
    bad = df[df["parse_ok"] == 0]
    if len(bad) > 0:
        print(f"⚠️ {len(bad)} filenames did not match the expected pattern.")
        print("Example bad ids:", bad["id"].head(5).tolist())

    out = ROOT / "dataset_manifest.csv"
    df.to_csv(out, index=False)
    print(f"✅ Saved {len(df)} rows to {out}")

if __name__ == "__main__":
    main()