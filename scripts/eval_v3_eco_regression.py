"""Replay the frozen v2.1 INT8 branches for v3 development. No blind evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "checkpoints/v3_baseline"
ECO = ROOT / "02_cleaned_v3/eco_val"
os.environ["SILVEREYE_ROOT"] = str(ROOT)
for key, sub in {"TEMP":"tmp", "TMP":"tmp", "TORCH_HOME":"torch", "HF_HOME":"huggingface",
                 "MODELSCOPE_CACHE":"modelscope", "NUMBA_CACHE_DIR":"numba",
                 "XDG_CACHE_HOME":"xdg", "PIP_CACHE_DIR":"pip"}.items():
    location = ROOT / ".cache" / sub
    location.mkdir(exist_ok=True, parents=True)
    os.environ[key] = str(location)
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps
from silvereye.inference import (_compute_vision_quality_vec, _pil_to_input_tensor,
                                 _extract_audio_windows_and_quality, _sigmoid)

FILTERS = {"source": "anull", "denoise": "afftdn=nr=18:nf=-35",
           "pitch_up": "rubberband=pitch=1.25", "pitch_down": "rubberband=pitch=0.8"}


def verify(folder):
    files = []
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
            raise ValueError(f"Checksum mismatch: {name}")
        files.append(path)
    return files


def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(BASE / name), opts, providers=["CPUExecutionProvider"])


def visual_probe(paths, temp):
    model = session("vision_branch.onnx")
    scores = {}
    for path in paths:
        # Diagnostic of full-frame sensitivity only. No Android ROI or UI filtering.
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        q, _ = _compute_vision_quality_vec(image)
        logit, = model.run(["logit_v"], {"img": _pil_to_input_tensor(image), "q_v": q})
        scores[path.name] = _sigmoid(logit.item() / temp)
    return scores


def audio_probe(ffmpeg, temp):
    model = session("audio_branch.onnx")
    df = pd.read_parquet(BASE / "audio_splits.parquet")
    real = df[(df.split == "val") & (df.label == 0) & (df.lang == "zh")
              & (df.speech_dur_sec > 1.5)].sort_values("sample_id")
    rows = []
    for source in ["CFAD-magicconversa", "CFAD-selfrecording"]:
        group = real[real.source == source].drop_duplicates("speaker_id").sample(10, random_state=42)
        for row in group.itertuples():
            scores = {}
            for key, effect in FILTERS.items():
                pcm = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", row.file_path,
                                      "-af", effect, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                     check=True, stdout=subprocess.PIPE).stdout
                specs, q, _ = _extract_audio_windows_and_quality(np.frombuffer(pcm, "<f4"), 16000)
                logits = [model.run(["logit_a"], {"spec": spec, "q_a": q})[0].item() for spec in specs]
                scores[key] = _sigmoid(np.percentile(logits, 75) / temp) if logits else None
            rows.append({"id": row.sample_id, "scores": scores})
    complete = [row["scores"] for row in rows if None not in row["scores"].values()]
    if not complete:
        raise ValueError("No complete pairs")
    summary = {}
    for key in FILTERS:
        values = np.array([s[key] for s in complete])
        summary[key] = {"median": float(np.median(values)), "ge_50": int((values >= .5).sum()),
                        "ge_80": int((values >= .8).sum()), "max": float(values.max())}
    return {"filters": FILTERS, "complete": len(complete), "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="D:/tools/ffmpeg/bin/ffmpeg.exe")
    args = parser.parse_args()
    verify(BASE)
    paths = verify(ECO)
    cal = json.loads((BASE / "calibration_v2.json").read_text(encoding="utf-8-sig"))
    report = {"baseline": cal["modelVersion"], "onnxruntime": ort.__version__,
              "full_frame_only": visual_probe(paths, cal["T_vs"]),
              "audio_val": audio_probe(args.ffmpeg, cal["T_as"])}
    (ECO / "baseline_v2_1.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Full frames:", len(paths), "Complete audio sets:", report["audio_val"]["complete"])
    print(json.dumps(report["audio_val"]["summary"], indent=2))


if __name__ == "__main__":
    main()
