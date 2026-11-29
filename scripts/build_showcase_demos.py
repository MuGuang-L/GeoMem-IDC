"""Build synchronized side-by-side comparison showcase MP4s locally via ffmpeg (0 GPU cost)."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "demos"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_ffmpeg(cmd):
    print("RUN:", " ".join(cmd[:6]), "...", cmd[-1])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{res.stderr[-1000:]}")


def make_3col(out_name: str, v1: Path, l1: str, v2: Path, l2: str, v3: Path, l3: str):
    # Each panel 640x360 with a 36px dark header bar -> total 1920x396
    fc = (
        f"[0:v]scale=640:360,pad=640:396:0:36:color=#1a1a1a,"
        f"drawtext=text='{l1}':fontcolor=white:fontsize=18:x=(w-text_w)/2:y=9[p0];"
        f"[1:v]scale=640:360,pad=640:396:0:36:color=#1a2a2a,"
        f"drawtext=text='{l2}':fontcolor=#80ffdb:fontsize=18:x=(w-text_w)/2:y=9[p1];"
        f"[2:v]scale=640:360,pad=640:396:0:36:color=#2b1116,"
        f"drawtext=text='{l3}':fontcolor=#ffd166:fontsize=18:x=(w-text_w)/2:y=9[p2];"
        f"[p0][p1][p2]hstack=inputs=3[v]"
    )
    out_path = OUT_DIR / out_name
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(v1), "-i", str(v2), "-i", str(v3),
        "-filter_complex", fc, "-map", "[v]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ])
    print(f"SAVED {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def make_2col(out_name: str, v1: Path, l1: str, v2: Path, l2: str):
    # Each panel 640x360 with a 36px dark header bar -> total 1280x396
    fc = (
        f"[0:v]scale=640:360,pad=640:396:0:36:color=#1a1a1a,"
        f"drawtext=expansion=none:text='{l1}':fontcolor=white:fontsize=19:x=(w-text_w)/2:y=9[p0];"
        f"[1:v]scale=640:360,pad=640:396:0:36:color=#2b1116,"
        f"drawtext=expansion=none:text='{l2}':fontcolor=#ffd166:fontsize=19:x=(w-text_w)/2:y=9[p1];"
        f"[p0][p1]hstack=inputs=2[v]"
    )
    out_path = OUT_DIR / out_name
    run_ffmpeg([
        "ffmpeg", "-y", "-i", str(v1), "-i", str(v2),
        "-filter_complex", fc, "-map", "[v]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ])
    print(f"SAVED {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


# 1. Dev 3-column demos
b0_dev = ROOT / "outputs/eval_b0_dev/samples/matrix-game-3-b0"
p3_mp4 = ROOT / "outputs/phase3_dev12/showcase_mp4s"

make_3col(
    "demo_dev04_env_lrud_3col.mp4",
    b0_dev / "environment/lrud_sym_0p75dpf/case_dev_04_env_lrud/video.mp4",
    "B0 Baseline (RPE 1.004 | Rec 0.151 | Q30 1/2)",
    p3_mp4 / "stage1_pitchfix_dev_04_env_lrud.mp4",
    "Stage 1+PitchFix (RPE 0.572 | Rec 0.148 | Cyan Fog)",
    p3_mp4 / "hindsight_idc_v3_dev_04_env_lrud.mp4",
    "Ours Full (RPE 0.338 | Rec 0.425 | Q30 2/2 Clean)",
)

make_3col(
    "demo_dev02_env_lrlr_3col.mp4",
    b0_dev / "environment/lrlr_sym_0p75dpf/case_dev_02_env_lrlr/video.mp4",
    "B0 Baseline (RPE 0.328 | Rec 0.371)",
    p3_mp4 / "stage1_pitchfix_dev_02_env_lrlr.mp4",
    "Stage 1+PitchFix (RPE 0.355 | Rec 0.482)",
    p3_mp4 / "hindsight_idc_v3_dev_02_env_lrlr.mp4",
    "Ours Full (RPE 0.239 | Rec 0.572 | Img 0.767)",
)

make_3col(
    "demo_dev10_hum_lrlrlr_3col.mp4",
    b0_dev / "human/lrlrlr_sym_1dpf/case_dev_10_hum_lrlrlr_s/video.mp4",
    "B0 Baseline (HumID Q30 0.535 | Img 0.618)",
    p3_mp4 / "stage1_pitchfix_dev_10_hum_lrlrlr_s.mp4",
    "Stage 1+PitchFix (Img 0.621)",
    p3_mp4 / "hindsight_idc_v3_dev_10_hum_lrlrlr_s.mp4",
    "Ours Full (0-Wt IDC | Raw ID 0.770 | Zero Fog)",
)

# 2. BLIND Heldout 2-column demos
p4_mp4 = ROOT / "outputs/phase4_heldout12/showcase_mp4s"

make_2col(
    "demo_hold04_env_lrud_blind_2col.mp4",
    p4_mp4 / "b0_hold_04_env_lrud.mp4",
    "BLIND B0 Baseline (RPE 1.087 | Rec 0.261 | Q30 1/2)",
    p4_mp4 / "hindsight_idc_v3_hold_04_env_lrud.mp4",
    "BLIND Ours Full (RPE 0.423 [-61%] | Rec 0.380 | Q30 2/2)",
)

make_2col(
    "demo_hold02_env_lrlr_blind_2col.mp4",
    p4_mp4 / "b0_hold_02_env_lrlr.mp4",
    "BLIND B0 Baseline (RPE 0.326 | Rec 0.300)",
    p4_mp4 / "hindsight_idc_v3_hold_02_env_lrlr.mp4",
    "BLIND Ours Full (RPE 0.218 [-33%] | Rec 0.400 [+33%])",
)

make_2col(
    "demo_hold10_hum_lrlrlr_blind_2col.mp4",
    p4_mp4 / "b0_hold_10_hum_lrlrlr_s.mp4",
    "BLIND B0 Baseline (HumID Q30 0.000 | App 0.000 | Q30 0/3)",
    p4_mp4 / "hindsight_idc_v3_hold_10_hum_lrlrlr_s.mp4",
    "BLIND Ours Full (HumID Q30 0.538 | App 0.849 | Q30 2/3)",
)

print("ALL 6 SHOWCASE COMPARISON DEMOS COMPLETE!")
