import subprocess
from pathlib import Path
import imageio_ffmpeg


def separate_video_audio(filename):
    script_folder = Path(__file__).parent
    input_path = script_folder / filename

    if not input_path.exists():
        raise FileNotFoundError(f"Video file not found: {input_path}")

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    print("Using FFmpeg at:")
    print(ffmpeg_path)

    if not Path(ffmpeg_path).exists():
        raise FileNotFoundError(f"FFmpeg binary not found at: {ffmpeg_path}")

    video_output = script_folder / f"{input_path.stem}_video_only.mp4"
    audio_output = script_folder / f"{input_path.stem}_audio_only.mp3"

    subprocess.run([
        ffmpeg_path,
        "-i", str(input_path),
        "-an",
        "-c:v", "copy",
        str(video_output)
    ], check=True)

    subprocess.run([
        ffmpeg_path,
        "-i", str(input_path),
        "-vn",
        "-q:a", "0",
        "-map", "a",
        str(audio_output)
    ], check=True)

    print("Done!")
    print(f"Video saved as: {video_output}")
    print(f"Audio saved as: {audio_output}")


separate_video_audio("first 5 secconds of my video.mp4")