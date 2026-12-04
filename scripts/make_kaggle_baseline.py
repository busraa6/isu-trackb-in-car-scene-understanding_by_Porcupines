"""Generates notebooks/kaggle_qwen_baseline.ipynb (the official Qwen2.5-VL-3B baseline, run on Kaggle).

Usage: python3 scripts/make_kaggle_baseline.py
"""
import json
from pathlib import Path

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

cells = [md(r"""
# ISU Track B — official Qwen2.5-VL-3B baseline (Kaggle)

This notebook runs the organisers' official baseline **unchanged**:
`QwenISUSystem`, `build_vocabulary`, `build_prompt`, `query_model`, `parse_json_answer`, `comparable_features`,
`feature_metrics` and the report format are imported from a pinned commit of the starter kit (`1c96d19`).
Our additions: data download, resuming from where a run stopped, writing progress to disk, and separate real/synthetic summaries.

**Running**
1. Right panel: *Accelerator* = **GPU T4 x2**, *Internet* = **On** (requires phone verification). Keep the notebook **Private**.
2. Top menu **Add-ons → Secrets → Add Secret**: Label = `HF_TOKEN`, Value = a *Read* token from
   huggingface.co/settings/tokens; once added, make sure the box next to it is ticked (attached). It also runs without a token,
   but Kaggle's shared IP hits the Hugging Face rate limit and the download becomes very slow.
3. Top right: **Save Version → Save & Run All (Commit)**. It runs in the background; the browser can be closed.
4. When it finishes, the *Output* tab has the `baseline_qwen25vl3b/` folder: `report.json`, `summary.json`, `per_feature.csv`, `predictions.jsonl`.

**If a run stops early (resume)**: before starting a new version, add the output of the previous version of this notebook
via *Add Input → Your Work → Notebooks* in the right panel. The notebook finds the `predictions.jsonl` files under
`/kaggle/input` and skips the finished images. It also stops cleanly after 11 hours and writes the report so far.

**The only known difference from the official setting**: the official code loads the model with `torch_dtype="auto"` (bf16).
Since the T4 does not support bf16, on this GPU the model is loaded in **fp32** and split across two GPUs (fp16 risks
corrupted output with Qwen-VL). On a GPU with bf16 support (L4, A100, L40S) the official setting is used exactly.
Latencies are measured on the T4 and are therefore not comparable with the leaderboard (L4).
"""),
code(r"""
import os, sys, json, time, random, subprocess, contextlib, io, platform
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
DRY_RUN = os.environ.get("ISU_DRY_RUN") == "1"          # local test: dummy model, no GPU
STARTERKIT_COMMIT = "1c96d196088c0573bc0c137ecef5aa78163e99ff"
DATASET_REVISION = "e9a8eb3ca955e5ef94631139a4044569a7b64163"   # HF main, 2026-10-27
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_HOURS = float(os.environ.get("ISU_MAX_HOURS", "11"))  # Kaggle session limit is 12 hours
EXCLUDED = {f"sample_{i:05d}" for i in range(30, 60)}     # team rule: this range is never used

if ON_KAGGLE:
    WORK = Path("/kaggle/working")
    SCRATCH = Path("/tmp/isu")                              # keep data and code out of the output
    KIT_DIR, DATA_DIR = SCRATCH / "Starterkit-ICSE-2027", SCRATCH / "data"
else:
    WORK = Path(os.environ["ISU_WORK"])
    KIT_DIR = Path(os.environ["ISU_KIT"])
    DATA_DIR = KIT_DIR / "data"
OUT = WORK / "baseline_qwen25vl3b"
OUT.mkdir(parents=True, exist_ok=True)
PRED_FILE = OUT / "predictions.jsonl"
print("ON_KAGGLE", ON_KAGGLE, "DRY_RUN", DRY_RUN, "OUT", OUT)

# GPU check first: a run started without a GPU stops within seconds, before downloading data, with a clear message
if not DRY_RUN:
    import torch
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu == 0:
        raise RuntimeError("NO GPU: this version started without a GPU. In the editor, right panel → Session options → "
                           "set Accelerator = GPU T4 x2 (if the weekly GPU quota is not used up), then restart with Save Version.")
    names = [torch.cuda.get_device_name(i) for i in range(n_gpu)]
    if torch.cuda.get_device_capability(0)[0] < 8 and n_gpu < 2:
        raise RuntimeError(f"Only one GPU ({names}): this GPU does not support bf16, so the model is loaded in fp32 split "
                           "across two GPUs. Set Accelerator = GPU T4 x2, then restart with Save Version.")
    print("GPU:", names)
"""),
code(r"""
# Setup: the same transformers range as the official base image, a pinned starter kit commit, a pinned data revision
def download_data(snapshot_download, attempts=8):
    # Do not get stuck on the Hugging Face rate limit or a dropped connection: few parallel connections, wait and retry on error.
    # Downloaded files stay on disk; each attempt only fetches the missing ones.
    for attempt in range(1, attempts + 1):
        try:
            snapshot_download("ISU-Test/isu-challenge-dataset", repo_type="dataset", revision=DATASET_REVISION,
                              local_dir=str(DATA_DIR), allow_patterns=["images/*", "real/*", "labels/*"],
                              ignore_patterns=["*sample_0003*", "*sample_0004*", "*sample_0005*"], max_workers=4)
            return
        except Exception as e:
            wait = min(60 * attempt, 300)
            print(f"data download attempt {attempt}/{attempts} interrupted ({type(e).__name__}); downloading the rest in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError("data download failed: is Internet on? Try again later")

def load_hf_token():
    # Kaggle's shared IPs hit the Hugging Face rate limit (429) on anonymous downloads.
    # A token added under Add-ons → Secrets as HF_TOKEN is used if present; its value is never printed.
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = None
    if token:
        os.environ["HF_TOKEN"] = token.strip()
        print("HF token: read from Kaggle Secrets")
    else:
        print("no HF token: anonymous download, will wait at the rate limit (Add-ons → Secrets → HF_TOKEN recommended)")

def check_internet(hosts=("pypi.org", "huggingface.co", "github.com")):
    # If Internet is off, stop at once with a clear message instead of waiting for minutes
    import socket
    bad = []
    for host in hosts:
        try:
            socket.create_connection((host, 443), timeout=10).close()
        except OSError as e:
            bad.append(f"{host} ({type(e).__name__})")
    if bad:
        raise RuntimeError("INTERNET OFF or unreachable: " + ", ".join(bad) +
                           ". In the editor, right panel → Session options → set Internet = On, then restart with Save Version.")
    print("internet: ok")

def transformers_in_range():
    # No pip install needed if the official base image range (4.57 <= v < 5) is already installed
    try:
        from importlib.metadata import version
        from packaging.version import Version
        v = Version(version("transformers"))
        return Version("4.57") <= v < Version("5"), str(v)
    except Exception:
        return False, None

if ON_KAGGLE:
    check_internet()
    load_hf_token()
    ok, current = transformers_in_range()
    if ok:
        print(f"transformers {current} already in range, install skipped")
    else:
        print(f"transformers {current} -> installing 4.57–5")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57,<5", "accelerate", "huggingface_hub>=0.30"], check=True)
    if not KIT_DIR.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/isu-challenge/Starterkit-ICSE-2027.git", str(KIT_DIR)], check=True)
    subprocess.run(["git", "-C", str(KIT_DIR), "checkout", "-q", STARTERKIT_COMMIT], check=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"     # a stalled connection raises instead of hanging forever
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    from huggingface_hub import snapshot_download
    download_data(snapshot_download)
sys.path.insert(0, str(KIT_DIR / "track_b"))

# Data check: no file from the excluded range, counts as expected
bad = [p.name for p in DATA_DIR.rglob("*") if any(e in p.name for e in EXCLUDED)]
assert not bad, f"files from the excluded range found: {bad[:3]}"
n_lab = len(list((DATA_DIR / "labels").glob("*.json")))
n_img = len(list((DATA_DIR / "images").glob("*_sim.png")))
n_real = len(list((DATA_DIR / "real").glob("*_real.jpg")))
assert (n_lab, n_img, n_real) == (1000, 1000, 30), (n_lab, n_img, n_real)
head = subprocess.run(["git", "-C", str(KIT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == STARTERKIT_COMMIT or not ON_KAGGLE, head
print("data ok:", n_lab, "labels,", n_img, "synthetic,", n_real, "real; starter kit", head[:7])
"""),
code(r"""
# Official code
from evaluator_cli import QwenISUSystem, EvaluatorTrackB, TrackBDataLoader
from track_b_evaluator import (DEFAULT_IGNORED_FEATURES, build_prompt, build_vocabulary, comparable_features,
                               feature_metrics, normalize, parse_json_answer, query_model)

# Same scene list, vocabulary and prompt as the official EvaluatorTrackB (image_kind="both")
IGNORED = DEFAULT_IGNORED_FEATURES.copy()
scenes = TrackBDataLoader().load(DATA_DIR, "both")
scenes = [s for s in scenes if s[0].removesuffix("_sim") not in EXCLUDED]
vocabulary = build_vocabulary(scenes, IGNORED)
prompt = build_prompt(vocabulary)
print(len(scenes), "images,", len(vocabulary), "features")

# Order: real photos first, then paired synthetic, then the remaining synthetic images (shuffled with a fixed seed).
# The order does not affect the result; if the run stops early, the most valuable part is already done.
real = [s for s in scenes if not s[0].endswith("_sim")]
paired = [s for s in scenes if s[0].endswith("_sim") and int(s[0][7:12]) < 30]
rest = [s for s in scenes if s[0].endswith("_sim") and int(s[0][7:12]) >= 30]
random.Random(0).shuffle(rest)
ordered = real + paired + rest
assert len(ordered) == len(scenes) == len({s[0] for s in scenes})
"""),
code(r"""
import torch

class BaselineQwen(QwenISUSystem):
    # The official QwenISUSystem. Only difference: dtype/device_map are chosen per hardware; the raw answer is also kept.
    def __init__(self, dtype, device_map, **kw):
        self._dtype, self._device_map = dtype, device_map
        super().__init__(**kw)

    def _load_model(self):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        print(f"Loading {self.model_name}: dtype={self._dtype}, device_map={self._device_map}")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype=self._dtype, device_map=self._device_map).eval()

    def predict(self, image):  # same as the official predict; query_model's per-step tensor printout is silenced
        with contextlib.redirect_stdout(io.StringIO()):
            self.last_raw = query_model(self.model, self.processor, image, self.prompt, self.device)
        return parse_json_answer(self.last_raw) or {}

class DummySystem:  # for local dry runs only
    def __init__(self): self.prompt, self.last_raw = None, ""
    def set_prompt(self, p): self.prompt = p
    def name(self): return "dummy"
    def predict(self, image):
        if os.environ.get("ISU_DRY_EMPTY") == "1":   # test: the model never gives a valid answer
            return {}
        rng = random.Random(image.size[0] * 7 + len(self.prompt))
        return {k: rng.choice(v) for k, v in vocabulary.items()}

def make_system():
    if DRY_RUN:
        return DummySystem(), {"dtype": "none", "device_map": "none", "gpus": []}
    assert torch.cuda.is_available(), "no GPU: set Accelerator = GPU T4 x2 in the right panel"
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    major = torch.cuda.get_device_capability(0)[0]
    if major >= 8:                       # L4 / A100 / L40S: exactly the official setting
        dtype, device_map = "auto", "cuda"
    else:                                # T4 / P100: no bf16 -> fp32, split across two GPUs
        assert len(gpus) >= 2, f"{gpus}: fp32 needs two GPUs, set Accelerator = GPU T4 x2"
        dtype, device_map = torch.float32, "auto"
    system = BaselineQwen(dtype=dtype, device_map=device_map, model_name=MODEL_NAME, device="cuda")
    for i in range(torch.cuda.device_count()):
        print(f"GPU{i} {gpus[i]}: {torch.cuda.memory_allocated(i) / 2**30:.1f} GB used / "
              f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GB")
    return system, {"dtype": str(dtype), "device_map": device_map, "gpus": gpus}

def predict_with_retry(system, image):
    # On a transient out-of-memory error, empty the cache and retry once (greedy: the same input gives the same result)
    try:
        return system.predict(image)
    except torch.cuda.OutOfMemoryError:     # same name in old and new torch versions
        torch.cuda.empty_cache()
        return system.predict(image)
"""),
code(r"""
def read_rows(paths):
    rows = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["image"]] = r
    return rows

# Resume: predictions from this run and from previous versions (/kaggle/input)
previous = sorted(Path("/kaggle/input").rglob("predictions.jsonl")) if ON_KAGGLE else []
done = read_rows(previous + ([PRED_FILE] if PRED_FILE.exists() else []))
with PRED_FILE.open("w") as f:          # write the merged rows to a single file
    for r in done.values():
        f.write(json.dumps(r) + "\n")
todo = [s for s in ordered if s[0] not in done]
print(f"already done {len(done)}, remaining {len(todo)}")

run_info = {"starterkit_commit": STARTERKIT_COMMIT, "dataset_revision": DATASET_REVISION, "model": MODEL_NAME,
            "python": platform.python_version(), "torch": torch.__version__}
if todo:
    from PIL import Image
    t0 = time.time()
    system, hw = make_system()
    run_info.update(hw, load_seconds=round(time.time() - t0, 1))
    import transformers; run_info["transformers"] = transformers.__version__
    system.set_prompt(prompt)
    first_rows = []
    with PRED_FILE.open("a") as f:
        for i, (stem, image_path, label) in enumerate(todo, 1):
            if time.time() - t0 > MAX_HOURS * 3600:
                print(f"{MAX_HOURS} hours reached, stopping; the rest goes to the next version"); break
            image = Image.open(image_path).convert("RGB")
            error = None
            started = time.perf_counter()
            try:
                prediction = predict_with_retry(system, image)
            except Exception as e:      # as in the official run: error = empty answer
                prediction, error = {}, repr(e)[:300]
            first_rows.append((stem, prediction, error, system.last_raw))
            seconds = time.perf_counter() - started
            expected = comparable_features(label, IGNORED)
            matches = {k: normalize(prediction.get(k)) == normalize(v) for k, v in expected.items()}
            row = {"image": stem, "image_path": str(image_path), "expected": expected, "prediction": prediction,
                   "feature_matches": matches, "all_features_match": all(matches.values()),
                   "inference_seconds": seconds, "raw_answer": system.last_raw, "error": error}
            f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())
            if i == 1:
                print(f"first image {stem}: {seconds:.1f}s, {sum(matches.values())}/{len(matches)} correct, error={error}\nraw answer: {system.last_raw[:600]}", flush=True)
            if i == 5 and not any(p for _, p, _, _ in first_rows):
                # Stop at once instead of collecting empty predictions for hours: there is a setup or model error
                detail = "\n".join(f"{s}: error={e} raw={str(r)[:200]!r}" for s, _, e, r in first_rows)
                raise RuntimeError("No valid answer in any of the first 5 images, run stopped:\n" + detail)
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{len(done) + i}/{len(ordered)}] {stem}  {seconds:.1f}s  ~{el / i * (len(todo) - i) / 3600:.1f} hours left", flush=True)
"""),
code(r"""
# Report: the official EvaluatorTrackB._build_report format + real/synthetic split + per-feature accuracy
rows_by = read_rows([PRED_FILE])
rows = [rows_by[s[0]] for s in scenes if s[0] in rows_by]          # official scene order

class _Name:
    def name(self): return MODEL_NAME
report = EvaluatorTrackB(data_dir=DATA_DIR, isu_system=_Name(), image_kind="both",
                         output_path=OUT / "report.json", team_name="itu-bitirme")._build_report(rows, vocabulary, prompt)

def summary(sub):
    if not sub: return None
    m = feature_metrics(sub)
    return {"accuracy": m["accuracy"], "correct_features": m["correct_features"], "evaluated_features": m["evaluated_features"],
            "scene_exact_match": sum(r["all_features_match"] for r in sub) / len(sub), "images": len(sub),
            "empty_answers": sum(1 for r in sub if not r["prediction"]), "errors": sum(1 for r in sub if r.get("error")),
            "latency_seconds_mean": sum(r["inference_seconds"] for r in sub) / len(sub)}

real_rows = [r for r in rows if not r["image"].endswith("_sim")]
syn_rows = [r for r in rows if r["image"].endswith("_sim")]
report["metrics_by_kind"] = {"real": summary(real_rows), "synthetic": summary(syn_rows),
                             "paired_synthetic": summary([r for r in syn_rows if int(r["image"][7:12]) < 30])}
report["run_info"] = {**run_info, "complete": len(rows) == len(scenes), "images_done": len(rows), "images_total": len(scenes),
                      "note": "fp32 on T4 (no bf16); latency not comparable with L4" if "float32" in run_info.get("dtype", "") else ""}
(OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=True))

lines = ["feature,kind,evaluated,correct,accuracy"]
for kind, sub in (("real", real_rows), ("synthetic", syn_rows)):
    for feat in vocabulary:
        ms = [r["feature_matches"][feat] for r in sub if feat in r["feature_matches"]]
        if ms:
            lines.append(f"{feat},{kind},{len(ms)},{sum(ms)},{sum(ms) / len(ms):.4f}")
(OUT / "per_feature.csv").write_text("\n".join(lines) + "\n")
(OUT / "summary.json").write_text(json.dumps({"overall": summary(rows), **report["metrics_by_kind"], "run_info": report["run_info"]}, indent=2))
print(json.dumps({"overall": summary(rows), **report["metrics_by_kind"]}, indent=2))
print("complete" if report["run_info"]["complete"] else "INCOMPLETE: add the previous version's output as Input and run again")
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_qwen_baseline.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("written:", out)
