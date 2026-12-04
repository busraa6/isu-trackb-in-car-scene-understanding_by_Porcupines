"""B: fine-tune DINOv3-base with LoRA on the 14 v5 crops, with multi-task heads and twin consistency.

Model
  * DINOv3-base (frozen) + LoRA adapters (rank r, scale alpha/r) on the chosen linear layers of every block;
    the adapters are merged into the weights at export, so the submission's system.py does not change.
  * One linear head per scored feature on the concatenated [CLS, patch mean] features of that feature's v5 crops,
    after a fixed standardisation (mean/scale). This is exactly the head maths of the v5 system.py.
  * LP-FT: heads start from a linear probe on the frozen encoder (the G fold heads, the v5 heads for --final,
    or a probe fitted here) and LoRA starts at zero, so step 0 reproduces the v5 recipe.
Training data (fold k = everything outside CV fold k of isu.cvfolds; --final = everything)
  * synthetic: syn_pool + paired_syn, each once per epoch, sensor_v1 with probability --syn-aug;
  * real photos: each --real-repeat times per epoch with a lighter sensor_v1 at full resolution;
  * twin consistency: for every real photo in a batch its synthetic twin (identical scored labels) is encoded
    without gradient, and 1 - cos(real crop feature, twin crop feature) is added with weight --twin-weight.
Evaluation (fold mode): out-of-fold predictions for the syn_pool, paired_syn and real scenes of fold k (clean)
and for val_syn of fold k under the 14 perturbations, in the format of the G experiment (fp32, like system.py).
Export (--final): <export>/weights/dinov3-vitb16 (merged weights) + heads.npz/heads.json in the v5 format,
system.py/Dockerfile/licence copied from submission v5, and a live check of that system.py.

Every stage is cached in --out and resumable (checkpoint every --ckpt-every steps).

Usage:
  python scripts/train_lora_b.py --fold 0 --out cache/b/r16_tw0.5 --init-heads cache/g/folds   # one CV fold
  python scripts/train_lora_b.py --final --out cache/b/final --export submission/track_b_v6
  python scripts/train_lora_b.py --fold 0 --quick 24 --out cache/b_quick                       # CPU dry run
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.data import is_real  # noqa: E402
from isu.crops14 import ALL14, DINO_REPO, LAYOUT, crops14, embed14, image_rng, sensor_v1  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize  # noqa: E402
from isu.robustness import all_perturbations  # noqa: E402

V5_DIR = ROOT / "submission" / "track_b_v5"
LOCAL_DINO = V5_DIR / "weights" / "dinov3-vitb16"
FEATS = [f for f in SCORED_FEATURES if "constant" not in LAYOUT["features"][f]]
DIM = 1536


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin.weight.copy_(self.base.weight + (self.B @ self.A) * self.scale)
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin


def add_lora(model, targets, r, alpha, dropout, layers):
    """Wrap the target linear layers (q_proj, v_proj, o_proj, up_proj, down_proj, ...) of the chosen blocks."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for i, block in enumerate(model.layer):
        if i not in layers:
            continue
        for parent in (block.attention, block.mlp):
            for name in targets:
                if isinstance(getattr(parent, name, None), nn.Linear):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha, dropout))
                    n += 1
    return n


def merge_lora(model):
    for block in model.layer:
        for parent in (block.attention, block.mlp):
            for name, mod in list(parent.named_children()):
                if isinstance(mod, LoRALinear):
                    setattr(parent, name, mod.merged())
    return model


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


# ------------------------------------------------------------------ heads
class Heads(nn.Module):
    """Per feature: logit = w . ((x[crops] - mean) / scale) + b, i.e. the v5 head maths (class 1 if logit > 0)."""

    def __init__(self):
        super().__init__()
        self.idx = {f: [ALL14.index(c) for c in LAYOUT["features"][f]["crops"]] for f in FEATS}
        self.lin = nn.ModuleDict({f: nn.Linear(len(self.idx[f]) * DIM, 1) for f in FEATS})
        for f in FEATS:
            d = len(self.idx[f]) * DIM
            self.register_buffer(f"mean_{f}", torch.zeros(d))
            self.register_buffer(f"scale_{f}", torch.ones(d))

    def forward(self, x):                      # x [B, 14, 1536] -> logits [B, n_features]
        out = []
        for f in FEATS:
            z = x[:, self.idx[f]].flatten(1).float()
            z = (z - getattr(self, f"mean_{f}")) / getattr(self, f"scale_{f}")
            out.append(self.lin[f](z)[:, 0])
        return torch.stack(out, 1)

    @torch.no_grad()
    def load_v5(self, meta, arrays):
        for f in FEATS:
            assert meta["features"][f]["classes"] == LAYOUT["features"][f]["classes"], f
            assert meta["features"][f]["crops"] == LAYOUT["features"][f]["crops"], f
            getattr(self, f"mean_{f}").copy_(torch.as_tensor(arrays[f"{f}/mean"]))
            getattr(self, f"scale_{f}").copy_(torch.as_tensor(arrays[f"{f}/scale"]))
            coef = torch.as_tensor(arrays[f"{f}/coef"]).reshape(1, -1)
            self.lin[f].weight.copy_(coef)
            self.lin[f].bias.copy_(torch.as_tensor(arrays[f"{f}/intercept"]).reshape(1))

    def export(self, info):
        meta = {"crops": ALL14, "boxes": {k: list(v) for k, v in LAYOUT["boxes"].items()},
                "driver_boxes": {k: list(v) for k, v in LAYOUT["driver_boxes"].items()}, "features": {}, "train": info}
        arrays = {}
        for f in FEATS:
            meta["features"][f] = {"crops": LAYOUT["features"][f]["crops"], "classes": LAYOUT["features"][f]["classes"]}
            arrays[f"{f}/mean"] = getattr(self, f"mean_{f}").cpu().numpy().astype(np.float32)
            arrays[f"{f}/scale"] = getattr(self, f"scale_{f}").cpu().numpy().astype(np.float32)
            arrays[f"{f}/coef"] = self.lin[f].weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"{f}/intercept"] = self.lin[f].bias.detach().cpu().numpy().astype(np.float32)
        return meta, arrays


def load_heads_files(path):
    path = Path(path)
    return json.loads(path.with_suffix(".json").read_text()), dict(np.load(path.with_suffix(".npz")))


# ------------------------------------------------------------------ data
def label_matrix(scenes, ids):
    """[N, n_features] with 0/1 = index in the v5 classes, -1 = not scored (null)."""
    Y = np.full((len(ids), len(FEATS)), -1, np.int64)
    for n, i in enumerate(ids):
        e = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
        for j, f in enumerate(FEATS):
            if f in e:
                Y[n, j] = LAYOUT["features"][f]["classes"].index(normalize(e[f]))
    return Y


class TrainSet(torch.utils.data.Dataset):
    """Entries (scene id, view number). Real photos come with their twin's crops for the consistency term."""

    def __init__(self, scenes, entries, labels, args):
        self.scenes, self.entries, self.labels, self.a = scenes, entries, labels, args

    def __len__(self):
        return len(self.entries)

    def _syn(self, sid, view):
        rng = image_rng(self.a.seed * 1000 + view, sid)
        aug = rng.random() < self.a.syn_aug
        return crops14(Image.open(self.scenes[sid].image_path), (lambda x: sensor_v1(x, rng)) if aug else None)

    def __getitem__(self, k):
        sid, view = self.entries[k]
        y = torch.as_tensor(self.labels[sid])
        if is_real(sid):
            rng = image_rng(self.a.seed * 1000 + view, sid)
            im = Image.open(self.scenes[sid].image_path)
            s = im.size[0] / 960
            full, rest = crops14(im, lambda x: sensor_v1(x, rng, scale=s, strength=self.a.real_aug), transform_full_res=True)
            tw = f"{sid}_sim"
            if self.a.twin_weight > 0 and tw in self.scenes:
                tf, tr = self._syn(tw, view + 100_000)
                return full, rest, y, True, tf, tr
            return full, rest, y, True, None, None
        full, rest = self._syn(sid, view)
        return full, rest, y, False, None, None


def collate(batch):
    full, rest, y, real, tf, tr = zip(*batch)
    twin = [k for k, t in enumerate(tf) if t is not None]
    return {"full": torch.stack(full), "rest": torch.stack(rest), "y": torch.stack(y),
            "real": torch.tensor(real), "twin_of": torch.tensor(twin, dtype=torch.long),
            "twin_full": torch.stack([tf[k] for k in twin]) if twin else None,
            "twin_rest": torch.stack([tr[k] for k in twin]) if twin else None}


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, scenes, ids, pert=None):
        self.paths, self.pert = [str(scenes[i].image_path) for i in ids], pert

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, k):
        im = Image.open(self.paths[k])
        return crops14(im, all_perturbations()[self.pert][1] if self.pert else None)


def epoch_entries(train_syn, train_real, epoch, args):
    """Deterministic order of one epoch (so a resumed run skips exactly the finished steps)."""
    rng = random.Random(args.seed * 100 + epoch)
    entries = [(i, epoch) for i in train_syn] + [(i, epoch * 1000 + r) for i in train_real for r in range(args.real_repeat)]
    rng.shuffle(entries)
    return entries


# ------------------------------------------------------------------ stages
def build_model(args, device):
    from transformers import AutoModel
    src = args.model or (LOCAL_DINO if (LOCAL_DINO / "model.safetensors").exists() else DINO_REPO)
    model = AutoModel.from_pretrained(src, dtype=torch.float32)
    layers = range(model.config.num_hidden_layers - args.lora_layers, model.config.num_hidden_layers)
    n = add_lora(model, args.targets.split(","), args.rank, args.alpha, args.lora_dropout, set(layers))
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    print(f"encoder {src}: LoRA r={args.rank} on {n} linear layers (blocks {layers.start}-{layers.stop - 1})", flush=True)
    return model.to(device)


def frozen_probe(model, scenes, train_syn, train_real, out, args, device):
    """Linear probe on the frozen encoder (clean crops, real x20), fitted with the v5 pipeline. Cached."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    path = out / "probe_heads"
    if path.with_suffix(".npz").exists():
        return load_heads_files(path)
    ids = train_syn + train_real
    X = features(model, scenes, ids, None, device, args)
    Y = label_matrix(scenes, ids)
    w = np.array([20.0 if is_real(i) else 1.0 for i in ids])
    heads = Heads()
    meta = {"features": {}}
    arrays = {}
    for j, f in enumerate(FEATS):
        m = Y[:, j] >= 0
        Xf = X[m][:, heads.idx[f]].reshape(int(m.sum()), -1)
        C = LAYOUT["features"][f]["C"]
        if len(set(Y[m, j])) < 2:
            arrays.update({f"{f}/mean": np.zeros(Xf.shape[1]), f"{f}/scale": np.ones(Xf.shape[1]),
                           f"{f}/coef": np.zeros((1, Xf.shape[1])), f"{f}/intercept": np.array([10.0 if Y[m, j][0] else -10.0])})
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=2026))
            clf.fit(Xf, Y[m, j], logisticregression__sample_weight=w[m])
            sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
            arrays.update({f"{f}/mean": sc.mean_, f"{f}/scale": sc.scale_, f"{f}/coef": lr.coef_, f"{f}/intercept": lr.intercept_})
        meta["features"][f] = {"crops": LAYOUT["features"][f]["crops"], "classes": LAYOUT["features"][f]["classes"]}
    np.savez(path.with_suffix(".npz"), **{k: np.asarray(v, np.float32) for k, v in arrays.items()})
    path.with_suffix(".json").write_text(json.dumps(meta))
    return load_heads_files(path)


@torch.no_grad()
def features(model, scenes, ids, pert, device, args):
    """[N, 14, 1536] float32 features in fp32 (the precision of system.py)."""
    model.eval()
    dl = torch.utils.data.DataLoader(EvalSet(scenes, ids, pert), batch_size=args.eval_batch, num_workers=args.workers)
    out = [embed14(model, f.to(device), r.to(device)).float().cpu() for f, r in dl]
    return torch.cat(out).numpy() if out else np.zeros((0, 14, DIM), np.float32)


def train(model, heads, scenes, train_syn, train_real, out, args, device):
    labels = {i: y for i, y in zip(train_syn + train_real, label_matrix(scenes, train_syn + train_real))}
    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr_lora, "weight_decay": args.wd},
                             {"params": heads.lin.parameters(), "lr": args.lr_head, "weight_decay": args.wd}])
    steps_per_epoch = math.ceil((len(train_syn) + len(train_real) * args.real_repeat) / args.batch)
    total = steps_per_epoch * args.epochs if not args.max_steps else min(args.max_steps, steps_per_epoch * args.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    amp = args.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ckpt, step, log = out / "ckpt.pt", 0, []
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st["lora"], strict=False)
        heads.load_state_dict(st["heads"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step, log = st["step"], st["log"]
        print(f"resumed at step {step}/{total}", flush=True)

    def save():
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"lora": lora_state(model), "heads": heads.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "log": log}, tmp)
        tmp.replace(ckpt)

    t0, run = time.time(), {"cls": 0.0, "twin": 0.0, "n": 0}
    while step < total:
        epoch, k0 = divmod(step, steps_per_epoch)
        entries = epoch_entries(train_syn, train_real, epoch, args)[k0 * args.batch:]
        ds = TrainSet(scenes, entries, labels, args)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers, collate_fn=collate,
                                         shuffle=False, drop_last=False, pin_memory=device.startswith("cuda"),
                                         persistent_workers=False)
        model.train()
        for b in dl:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                x = embed14(model, b["full"].to(device), b["rest"].to(device))
                logits = heads(x)
                y = b["y"].to(device)
                m = y >= 0
                l_cls = Fn.binary_cross_entropy_with_logits(logits[m].float(), y[m].float())
                l_twin = torch.zeros((), device=device)
                if b["twin_full"] is not None and args.twin_weight > 0:
                    with torch.no_grad():
                        t = embed14(model, b["twin_full"].to(device), b["twin_rest"].to(device)).float()
                    r = x[b["twin_of"].to(device)].float()
                    l_twin = (1 - Fn.cosine_similarity(r, t, dim=-1)).mean()
                loss = l_cls + args.twin_weight * l_twin
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora + list(heads.lin.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run["cls"] += float(l_cls)
            run["twin"] += float(l_twin)
            run["n"] += 1
            if step % args.log_every == 0 or step == total:
                entry = {"step": step, "epoch": epoch, "cls": run["cls"] / run["n"], "twin": run["twin"] / run["n"],
                         "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
                log.append(entry)
                print(f"  step {step}/{total} ep {epoch} cls {entry['cls']:.4f} twin {entry['twin']:.4f} "
                      f"{entry['elapsed_s']}s", flush=True)
                run = {"cls": 0.0, "twin": 0.0, "n": 0}
            if step % args.ckpt_every == 0 or step == total:
                save()
            if step >= total:
                break
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    model.eval()


@torch.no_grad()
def predict_rows(model, heads, scenes, ids, set_of, cond, fold, device, args, pert=None):
    X = features(model, scenes, ids, pert, device, args)
    P = torch.sigmoid(heads.cpu()(torch.as_tensor(X))).numpy() if len(ids) else np.zeros((0, len(FEATS)))
    heads.to(device)
    rows = []
    for i, p in zip(ids, P):
        e = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
        for j, f in enumerate(FEATS):
            if f in e:
                cls = LAYOUT["features"][f]["classes"]
                rows.append((i, set_of[i], cond, fold, f, normalize(e[f]), float(p[j]), cls[int(p[j] > 0.5)]))
    return rows


def evaluate(model, heads, scenes, sets, fold_of, k, out, args, device, name="oof"):
    set_of = {i: s for s in ("train_syn", "val_syn", "extra", "paired_syn", "real") for i in sets[s]}
    test = [i for s in ("syn_pool", "paired_syn", "real") for i in sets[s] if fold_of[i] == k]
    rows = predict_rows(model, heads, scenes, test, set_of, "clean", k, device, args)
    val = [i for i in sets["val_syn"] if fold_of[i] == k]
    perts = list(all_perturbations())[: (2 if args.quick else None)]
    for p in perts if args.eval_perts else []:
        rows += predict_rows(model, heads, scenes, val, set_of, p, k, device, args, pert=p)
    df = pd.DataFrame(rows, columns=["scene_id", "set", "condition", "fold", "feature", "label", "p1", "pred"])
    df["correct"] = df["label"] == df["pred"]
    df.to_csv(out / f"{name}.csv.gz", index=False)
    c = df[df["condition"] == "clean"]
    summary = {s: {"answers": int((c["set"].isin(g)).sum()), "errors": int((~c[c["set"].isin(g)]["correct"]).sum())}
               for s, g in (("syn_pool", ["train_syn", "val_syn", "extra"]), ("paired_syn", ["paired_syn"]), ("real", ["real"]))}
    pm = df[df["condition"] != "clean"].groupby("condition")["correct"].mean()
    summary["perturbed_val_syn_mean"] = float(pm.mean()) if len(pm) else None
    print(f"  {name} fold {k}: " + ", ".join(f"{s} {v['errors']}/{v['answers']} errors" for s, v in summary.items()
                                             if isinstance(v, dict)) + f", perturbed mean {summary['perturbed_val_syn_mean']}",
          flush=True)
    return summary


def export(model, heads, out_dir, info, args):
    """Merged encoder + v5-format heads + v5 system.py/Dockerfile; then a live check of that system.py."""
    out_dir = Path(out_dir)
    w = out_dir / "weights"
    w.mkdir(parents=True, exist_ok=True)
    for f in ("system.py", "Dockerfile"):
        shutil.copy(V5_DIR / f, out_dir / f)
    enc = merge_lora(model).cpu().float()
    enc.save_pretrained(w / "dinov3-vitb16", safe_serialization=True)
    shutil.copy(V5_DIR / "weights" / "dinov3-vitb16" / "LICENSE.md", w / "dinov3-vitb16" / "LICENSE.md")
    meta, arrays = heads.cpu().export(info)
    np.savez(w / "heads.npz", **arrays)
    (w / "heads.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {out_dir}", flush=True)
    return enc


@torch.no_grad()
def live_check(out_dir, scenes, ids, enc, heads, device, args):
    """system.py from the export folder must give the same answers as this script (fp32, no rules)."""
    sys.path.insert(0, str(ROOT / "Starterkit-ICSE-2027" / "track_b"))
    sys.path.insert(0, str(out_dir))
    import importlib
    sys.modules.pop("system", None)
    system = importlib.import_module("system")
    s = system.create_system(device)
    agree = total = 0
    diffs, secs = [], []
    X = features(enc.to(device), scenes, ids, None, device, args)
    P = (torch.sigmoid(heads.cpu()(torch.as_tensor(X))).numpy() > 0.5)
    for i, x_ref, p_ref in zip(ids, X, P):
        im = Image.open(scenes[i].image_path)
        x = s.features(im)
        diffs.append(float(np.abs(x - x_ref).max() / (np.abs(x_ref).max() + 1e-9)))
        t = time.time()
        out = s.predict(im)
        secs.append(time.time() - t)
        for j, f in enumerate(FEATS):
            total += 1
            raw = LAYOUT["features"][f]["classes"][int(p_ref[j])]
            agree += out[f] == raw
    print(f"live check: answers {agree}/{total} agree (rules may change a few), max relative feature difference "
          f"{max(diffs):.5f}, {np.mean(secs[1:] or secs):.3f} s/image on {s.device}", flush=True)
    return {"agree": agree, "total": total, "max_feature_diff": max(diffs), "sec_per_image": float(np.mean(secs[1:] or secs))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fold", type=int, help="CV fold to hold out (0-4)")
    ap.add_argument("--final", action="store_true", help="train on everything and export")
    ap.add_argument("--out", type=Path, required=True, help="run folder (cache, checkpoints, results)")
    ap.add_argument("--export", type=Path, default=ROOT / "submission" / "track_b_v6", help="--final: submission folder")
    ap.add_argument("--init-heads", default="auto",
                    help="'auto' (G fold heads if --g-folds has them / v5 heads for --final / else a probe), 'probe', or a heads file stem")
    ap.add_argument("--g-folds", type=Path, default=ROOT / "cache" / "g" / "folds")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8, help="images per step (each = 14 crops)")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-layers", type=int, default=12, help="adapt the last N blocks")
    ap.add_argument("--targets", default="q_proj,v_proj,o_proj,up_proj,down_proj")
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--twin-weight", type=float, default=0.5)
    ap.add_argument("--real-repeat", type=int, default=20)
    ap.add_argument("--real-aug", type=float, default=0.5, help="strength of sensor_v1 on real photos (0 = clean)")
    ap.add_argument("--syn-aug", type=float, default=0.5, help="probability of sensor_v1 on a synthetic view")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--eval-perts", type=int, default=1)
    ap.add_argument("--eval-init", action="store_true", help="also evaluate the step-0 model (= v5 recipe sanity check)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--live", type=int, default=20, help="--final: images for the live system.py check")
    ap.add_argument("--model", type=Path, help="local DINOv3 folder")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", type=int, default=0, metavar="N", help="CPU dry run with N synthetic scenes")
    args = ap.parse_args()
    assert (args.fold is not None) != args.final, "give exactly one of --fold k / --final"
    torch.manual_seed(args.seed)
    out = args.out / ("final" if args.final else f"fold{args.fold}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    if (out / "result.json").exists():
        print(f"{out}: already finished", flush=True)
        return

    scenes = CV.load_scenes()
    sets, fold_of = CV.sets_and_folds(scenes)
    if args.quick:
        sets = CV.subsample(sets, args.quick)
        args.max_steps = args.max_steps or 2
    k = -1 if args.final else args.fold
    train_syn = [i for i in sets["syn_pool"] + sets["paired_syn"] if fold_of[i] != k]
    train_real = [i for i in sets["real"] if fold_of[i] != k]
    print(f"{'final' if args.final else f'fold {k}'}: train {len(train_syn)} synthetic + {len(train_real)} real "
          f"x{args.real_repeat} (twin weight {args.twin_weight})", flush=True)

    device = args.device
    model = build_model(args, device)
    heads = Heads()
    src = args.init_heads
    if src == "auto":
        g = args.g_folds / f"heads_fold{k}"
        src = str(V5_DIR / "weights" / "heads") if args.final else (str(g) if g.with_suffix(".npz").exists() else "probe")
    meta, arrays = frozen_probe(model, scenes, train_syn, train_real, out, args, device) if src == "probe" else load_heads_files(src)
    heads.load_v5(meta, arrays)
    heads.to(device)
    print(f"heads initialised from {src}", flush=True)

    result = {"fold": k, "init_heads": src, "n_train_syn": len(train_syn), "n_train_real": len(train_real)}
    if args.eval_init and not args.final:
        result["init"] = evaluate(model, heads, scenes, sets, fold_of, k, out, args, device, name="oof_init")
    t = time.time()
    train(model, heads, scenes, train_syn, train_real, out, args, device)
    result["train_minutes"] = (time.time() - t) / 60
    if args.final:
        info = {"recipe": "B: DINOv3-base LoRA + twin consistency", "args": {k_: str(v) for k_, v in vars(args).items()},
                "syn_scenes": len(train_syn), "real": len(train_real)}
        ids = sets["val_syn"][: args.live] + sets["real"][: args.live]
        x_lora = features(model, scenes, ids, None, device, args)        # before merging the adapters
        enc = export(model, heads, args.export, info, args)
        x_merged = features(enc.to(device), scenes, ids, None, device, args)
        result["merge_max_relative_diff"] = float(np.abs(x_merged - x_lora).max() / (np.abs(x_lora).max() + 1e-9))
        print(f"LoRA merge check: max relative feature difference {result['merge_max_relative_diff']:.2e}", flush=True)
        result["live"] = live_check(args.export, scenes, ids, enc, heads, device, args)
    else:
        result["oof"] = evaluate(model, heads, scenes, sets, fold_of, k, out, args, device)
        torch.save(lora_state(model) | {f"heads.{n}": v.cpu() for n, v in heads.state_dict().items()}, out / "adapter.pt")
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
