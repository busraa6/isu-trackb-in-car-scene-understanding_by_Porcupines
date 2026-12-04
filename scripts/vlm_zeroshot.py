"""Zero-shot VLM baseline (charter work package 5.1): Qwen3-VL on the full image, official prompt, two decoders.

  free         exactly the official baseline procedure (track_b_evaluator.query_model), only with Qwen3-VL:
               system message = official prompt (build_prompt over the attribute vocabulary), user message = the
               image, greedy decoding, at most 512 new tokens, answer parsed with the official parse_json_answer.
  constrained  schema-constrained decoding: the assistant answer is forced into the JSON schema, key by key in
               vocabulary order ({"key": "<value>", ...}); at every value position only the allowed values of that
               key can be chosen (the one whose first token has the highest log-probability). The output is valid
               and complete by construction; no free text is generated.
Both use the same model, prompt and image; raw outputs and outputs after the consistency rules (isu.rules) are
reported separately. Nothing is tuned on the evaluated images.

Sets: real (30), paired_syn (their twins), val_syn (146). Results are appended per image (resumable).
Outputs (<out>/<model tag>/<mode>/): predictions.jsonl, summary.json; <out>/vlm_summary.json collects all runs.

Usage:
  python scripts/vlm_zeroshot.py --model Qwen/Qwen3-VL-4B-Instruct --modes constrained free --out cache/vlm
  python scripts/vlm_zeroshot.py --tiny --quick 3 --out cache/vlm_quick       # CPU dry run with a tiny random model
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, build_prompt, build_vocabulary, parse_json_answer  # noqa: E402
from isu.rules import RuleLayer  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name, tiny):
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(name)
    if tiny:                                    # random weights, 1 text + 1 vision layer: code-path test only
        cfg = AutoConfig.from_pretrained(name)
        cfg.text_config.num_hidden_layers = 1
        cfg.vision_config.depth = 1
        cfg.vision_config.deepstack_visual_indexes = [0]
        model = Qwen3VLForConditionalGeneration(cfg).eval()
        return model, proc
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").eval().to(DEVICE)
    return model, proc


def messages(prompt, image):
    return [{"role": "system", "content": [{"type": "text", "text": prompt}]},
            {"role": "user", "content": [{"type": "image", "image": image}]}]


@torch.inference_mode()
def predict_free(model, proc, prompt, image, max_new_tokens):
    """Official query_model, unchanged except for the model class."""
    text = proc.apply_chat_template(messages(prompt, image), tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    answer = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return parse_json_answer(answer), answer


class Constrained:
    """Key-by-key schema-constrained decoding over the vocabulary (one forward pass per key)."""

    def __init__(self, proc, vocab):
        self.proc, self.vocab, self.tok = proc, vocab, proc.tokenizer

    def value_tokens(self, context, values):
        """First token of each allowed value in the context (BPE may merge across the opening quote, so the
        candidates are tokenized together with the context and the first differing token is taken)."""
        base = self.tok.encode(context, add_special_tokens=False)
        firsts = []
        for v in values:
            ids = self.tok.encode(context + v + '"', add_special_tokens=False)
            k = 0
            while k < len(base) and k < len(ids) and base[k] == ids[k]:
                k += 1
            firsts.append((k, ids[k]))
        return firsts

    @torch.inference_mode()
    def __call__(self, model, prompt, image, use_cache=True):
        """The image and prompt are encoded once (prefill); every key then only feeds the new answer tokens on top
        of the key/value cache. Positions follow the model's own rope bookkeeping through `cache_position`, as in
        generate(). use_cache=False re-encodes everything per key (slow reference path, used to verify the cache)."""
        head = self.proc.apply_chat_template(messages(prompt, image), tokenize=False, add_generation_prompt=True)
        cache, n_head, fed = None, 0, []
        if use_cache:
            inputs = self.proc(text=[head], images=[image], return_tensors="pt").to(model.device)
            o = model(**inputs, use_cache=True, logits_to_keep=1)
            cache, n_head = o.past_key_values, inputs["input_ids"].shape[1]
        answer, out, margins = "{", {}, {}
        for n, (key, values) in enumerate(self.vocab.items()):
            answer += ("" if n == 0 else ", ") + f'"{key}": "'
            firsts = self.value_tokens(answer, values)
            cut = min(k for k, _ in firsts)        # score at the first position where the candidates can differ
            target = self.tok.encode(answer, add_special_tokens=False)[:cut]
            if use_cache:
                common = 0
                while common < min(len(fed), len(target)) and fed[common] == target[common]:
                    common += 1
                if common == len(target):          # logits for the last target token are needed again
                    common -= 1
                if common < len(fed):
                    cache.crop(n_head + common)
                    fed = fed[:common]
                new = target[len(fed):]
                pos = torch.arange(n_head + len(fed), n_head + len(fed) + len(new), device=model.device)
                o = model(input_ids=torch.tensor([new], device=model.device), past_key_values=cache, use_cache=True,
                          cache_position=pos, logits_to_keep=1)
                cache, fed = o.past_key_values, fed + new
                lp = o.logits[0, -1].float().log_softmax(-1)
            else:
                text = head + self.tok.decode(target)
                inputs = self.proc(text=[text], images=[image], return_tensors="pt").to(model.device)
                lp = model(**inputs, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
            scores = [float(lp[t]) for _, t in firsts]
            best = max(range(len(values)), key=lambda j: scores[j])
            out[key] = values[best]
            margins[key] = sorted(scores)[-1] - sorted(scores)[-2] if len(scores) > 1 else 0.0
            answer += values[best] + '"'
        return out, answer + "}", margins


def run_mode(mode, model, proc, prompt, vocab, scenes, ids, out_dir, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "predictions.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["image"]] = r
    con = Constrained(proc, vocab) if mode == "constrained" else None
    t0 = time.time()
    with path.open("a") as f:
        for n, i in enumerate(ids):
            if i in done:
                continue
            image = Image.open(scenes[i].image_path).convert("RGB")
            t = time.perf_counter()
            if mode == "free":
                pred, raw = predict_free(model, proc, prompt, image, args.max_new_tokens)
                extra = {"raw": raw}
            else:
                pred, raw, margins = con(model, prompt, image)
                extra = {"margins": margins}
            sec = time.perf_counter() - t
            r = {"image": i, "prediction": pred or {}, "seconds": sec, **extra}
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[i] = r
            if n % 10 == 0:
                print(f"  {mode}: {len(done)}/{len(ids)}  {sec:.1f}s/image  {time.time() - t0:.0f}s", flush=True)
    preds = {i: done[i]["prediction"] for i in ids}
    secs = {i: done[i]["seconds"] for i in ids}
    rules = RuleLayer.from_labels([s.label for s in scenes.values()])
    ruled = {i: rules.apply(dict(p))[0] for i, p in preds.items()}
    res = {}
    for tag, p in (("raw", preds), ("rules", ruled)):
        _, summ = evaluate_predictions(p, scenes, ids, secs)
        res[tag] = {k: summ[k] for k in ("overall", "real", "synthetic", "estimated_test_accuracy")}
        res[tag]["per_feature_real"] = {f: v["accuracy_real"] for f, v in summ["per_feature"].items() if v["accuracy_real"] is not None}
    res["parse_failures"] = sum(1 for i in ids if not done[i]["prediction"])
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--modes", nargs="+", default=["constrained", "free"])
    ap.add_argument("--sets", nargs="+", default=["real", "paired_syn", "val_syn"])
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "vlm")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--quick", type=int, default=0, metavar="N", help="only N images per set")
    ap.add_argument("--tiny", action="store_true", help="random tiny model (CPU code-path test)")
    args = ap.parse_args()
    scenes = load_all()
    base = [(i, s.image_path, s.label) for i, s in scenes.items() if s.source == "base"]
    vocab = build_vocabulary(base, DEFAULT_IGNORED_FEATURES)       # what the official evaluator builds on base data
    prompt = build_prompt(vocab)
    sp = S.load()
    ids = [i for k in args.sets for i in (sp["sets"][k][: args.quick] if args.quick else sp["sets"][k])]
    model, proc = load_model(args.model, args.tiny)
    tag = args.model.split("/")[-1] + ("-tiny" if args.tiny else "")
    print(f"{tag} on {DEVICE}; {len(ids)} images; vocabulary {len(vocab)} keys", flush=True)
    allres_path = args.out / "vlm_summary.json"
    allres = json.loads(allres_path.read_text()) if allres_path.exists() else {}
    for mode in args.modes:
        res = run_mode(mode, model, proc, prompt, vocab, scenes, ids, args.out / tag / mode, args)
        allres[f"{tag}/{mode}"] = res
        args.out.mkdir(parents=True, exist_ok=True)
        allres_path.write_text(json.dumps(allres, indent=1))
        for t in ("raw", "rules"):
            r = res[t]
            part = [f"{d} {r[d]['accuracy']:.2%} (exact {r[d]['scene_exact_match']:.0%})" for d in ("real", "synthetic") if r[d]]
            est = r["estimated_test_accuracy"]
            print(f"{tag}/{mode} [{t}]  " + "  ".join(part) + (f"  est. test {est:.2%}" if est is not None else "")
                  + f"  {r['overall']['latency_seconds_mean']:.1f} s/image  parse failures {res['parse_failures']}", flush=True)


if __name__ == "__main__":
    main()
