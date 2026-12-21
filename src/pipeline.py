"""Experiment pipeline for the Kazakh/Russian complaint project (Option C).

Setups compared: few-shot prompting, LoRA, QLoRA (4-bit) on Qwen2.5-0.5B-Instruct.

Commands (run from the repo root):
    python src/pipeline.py all --smoke      # 10-minute dry run on tiny data
    python src/pipeline.py all              # full run: select rank on val, final on test, report
    python src/pipeline.py select|final|tokens|report
    python src/pipeline.py demo --adapter runs/lora_r8_seed0 --text "Заказ не пришёл"

The test set is only read by the `final` stage (and by `tokens`, which only counts tokens).
In --smoke mode the `final` stage uses a small slice of the VALIDATION data instead.
"""
import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (ALLOWED, FIELDS, bootstrap_mean, is_hallucination, field_scores, paired_bootstrap, parse_output)

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_NEW = 64          # enough for the JSON line; the reply is not scored
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DIRS = {}

SYSTEM = (
    "You are a customer-support assistant. The customer complaint is written in Kazakh, "
    "Russian, or a mix of both.\n"
    "Answer with two parts. Part 1 (first line): one JSON object with exactly the keys "
    '"product", "problem_type", "customer_request", "language". '
    "Part 2 (next line): a short polite reply to the customer in the same language as the complaint.\n"
    "Allowed values:\n"
    "product: electronics, clothing, shoes, home_appliances, food, cosmetics, furniture, other\n"
    "problem_type: defect, wrong_item, late, general_complaint\n"
    "customer_request: refund, replacement, compensation, status_info, other\n"
    "language: kk, ru, mixed\n"
    "Rules: use product=other if the text does not say what the product is. "
    "Use customer_request=other unless the customer clearly asks for something. "
    "If several problem types fit, choose the first in this order: wrong_item, defect, late, "
    "general_complaint. "
    "defect = broken, not working, damaged, dirty, spoiled, missing or mismatched parts. "
    "wrong_item = different from what was ordered or from the photo/description. "
    "late = delivery delayed or not arrived. "
    "general_complaint = unhappy, but no concrete incident."
)


# ----------------------------------------------------------------------------
# helpers (no torch needed)
# ----------------------------------------------------------------------------
def set_dirs(tag=""):
    for k in ("results", "predictions", "logs", "runs"):
        DIRS[k] = Path(f"{k}{tag}")
        DIRS[k].mkdir(parents=True, exist_ok=True)
    (DIRS["predictions"] / "val").mkdir(exist_ok=True)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_data(smoke):
    train = read_csv(os.environ.get("TRAIN_CSV", "data/train.csv"))
    val = read_csv(os.environ.get("VAL_CSV", "data/val.csv"))
    test = read_csv(os.environ.get("TEST_CSV", "data/test_set.csv"))
    if smoke:
        rng = random.Random(0)
        train, val = rng.sample(train, 24), rng.sample(val, 8)
    return train, val, test


def target_text(row):
    gold = {k: row[k] for k in FIELDS}
    return json.dumps(gold, ensure_ascii=False) + "\n" + row.get("reply", "")


def save_predictions(path, rows, raws):
    cols = (["id", "text", "language"] + [f"gold_{k}" for k in FIELDS] + ["raw_output"]
            + [f"pred_{k}" for k in FIELDS] + ["example_score", "valid_json", "hallucination"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row, raw in zip(rows, raws):
            pred = parse_output(raw)
            sc = field_scores(pred, row)
            w.writerow([row["id"], row["text"], row["language"]] + [row[k] for k in FIELDS]
                       + [raw.replace("\n", "\\n")]
                       + ([pred[k] for k in FIELDS] if pred else ["", "", "", ""])
                       + [sum(sc) / 4, int(pred is not None), int(is_hallucination(pred, row))])


def summarize_predictions(path):
    rows = read_csv(path)
    ex = np.array([float(r["example_score"]) for r in rows])
    out = {
        "n": len(rows),
        "main_acc": float(ex.mean()),
        "valid_json": float(np.mean([int(r["valid_json"]) for r in rows])),
        "halluc": float(np.mean([int(r["hallucination"]) for r in rows])),
    }
    for k in FIELDS:
        out[f"acc_{k}"] = float(np.mean([int(r[f"pred_{k}"] == r[f"gold_{k}"]) for r in rows]))
    return out


def log_experiment(stats):
    path = DIRS["logs"] / "experiments.csv"
    new = not path.exists()
    cols = ["timestamp", "stage", "setup", "rank", "seed", "split", "n", "main_acc", "valid_json",
            "halluc", "acc_product", "acc_problem_type", "acc_customer_request", "acc_language",
            "trainable_params", "train_time_s", "train_peak_mb", "infer_peak_mb", "latency_s",
            "status", "error"]
    stats = dict(stats, timestamp=datetime.now().isoformat(timespec="seconds"))
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(stats)


# ----------------------------------------------------------------------------
# model code (needs torch / transformers / peft)
# ----------------------------------------------------------------------------
def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_env():
    import torch
    import transformers
    lines = [f"python {sys.version.split()[0]}", f"platform {platform.platform()}",
             f"torch {torch.__version__}", f"transformers {transformers.__version__}",
             f"model {MODEL_NAME}"]
    for pkg in ("peft", "bitsandbytes", "accelerate", "pandas", "numpy"):
        try:
            mod = __import__(pkg)
            lines.append(f"{pkg} {mod.__version__}")
        except Exception:
            lines.append(f"{pkg} not installed")
    if torch.cuda.is_available():
        lines.append(f"gpu {torch.cuda.get_device_name(0)}")
    (DIRS["logs"] / "env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def load_model(quant=False, fp16=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if quant:
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=cfg,
                                                     device_map={"": 0})
    else:
        dtype = torch.float16 if fp16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to("cuda")
    return tok, model


def chat_prompt(tok, text, shots=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        msgs += [{"role": "user", "content": s["text"]},
                 {"role": "assistant", "content": target_text(s)}]
    msgs.append({"role": "user", "content": text})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def choose_shots(train, seed):
    """4 examples: one kk, one ru, one mixed, one with a real request. Seed changes which."""
    rng = random.Random(seed)
    pick = lambda rows: rng.choice(rows)
    shots = [pick([r for r in train if r["language"] == "kk"]),
             pick([r for r in train if r["language"] == "ru"]),
             pick([r for r in train if r["language"] == "mixed"]),
             pick([r for r in train if r["customer_request"] != "other"])]
    rng.shuffle(shots)
    return shots


def generate(tok, model, prompts, bs=8):
    import torch
    model.eval()
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for g in gen[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(g, skip_special_tokens=True).strip())
    return outs


def measure_latency(tok, model, prompts, n=10):
    import torch
    ts = []
    for p in prompts[:n + 1]:
        enc = tok([p], return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return float(np.mean(ts[1:]))  # first call is warm-up


def build_train_tensors(tok, rows, max_len=512):
    data = []
    for r in rows:
        prompt = chat_prompt(tok, r["text"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target_text(r) + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p_ids + t_ids)[:max_len]
        labels = ([-100] * len(p_ids) + t_ids)[:max_len]
        data.append((ids, labels))
    return data


def train_lora(rank, seed, quant, train_rows, epochs=3, lr=2e-4, bs=2, accum=4):
    # micro-batch 2 x 4 accumulation steps = effective batch of 8 (the 152k-token vocabulary
    # makes the logits huge, so a real batch of 8 does not fit on a 15 GB T4)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    set_seed(seed)
    tok, model = load_model(quant=quant)
    model.config.use_cache = False
    if quant:
        model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                     target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  trainable params: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    data = build_train_tensors(tok, train_rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_total = epochs * math.ceil(math.ceil(len(data) / bs) / accum)
    warm = max(1, int(0.1 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps_total - s) / max(1, steps_total - warm))))
    try:
        scaler = torch.amp.GradScaler("cuda")
    except Exception:  # older torch
        scaler = torch.cuda.amp.GradScaler()
    rng = random.Random(seed)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    step = 0
    pending = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), bs):
            batch = [data[j] for j in order[i:i + bs]]
            L = max(len(x[0]) for x in batch)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in batch]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss / accum).backward()
            pending += 1
            if pending == accum or i + bs >= len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                pending = 0
            losses.append(loss.item())
        print(f"  epoch {ep + 1}/{epochs} mean loss {np.mean(losses):.4f}")
    stats = {"trainable_params": trainable, "train_time_s": round(time.time() - t0, 1),
             "train_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
    if quant:  # gradient checkpointing disables the KV cache and would slow QLoRA inference unfairly
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
    model.config.use_cache = True
    return tok, model, stats


def cleanup(*objs):
    import torch
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def run_one(setup, seed, rank, train, eval_rows, epochs, pred_path, stage, split, save_adapter):
    import torch
    stats = {"stage": stage, "setup": setup, "rank": rank if setup != "fewshot" else "",
             "seed": seed, "split": split, "n": len(eval_rows), "status": "ok"}
    shots = ()
    model = tok = None
    try:
        print(f"[{stage}] {setup} rank={rank} seed={seed} split={split}")
        if setup == "fewshot":
            set_seed(seed)
            tok, model = load_model(quant=False, fp16=True)
            shots = choose_shots(train, seed)
        else:
            tok, model, tstats = train_lora(rank, seed, setup == "qlora", train, epochs=epochs)
            stats.update(tstats)
        prompts = [chat_prompt(tok, r["text"], shots) for r in eval_rows]
        torch.cuda.reset_peak_memory_stats()
        stats["latency_s"] = round(measure_latency(tok, model, prompts), 3)
        raws = generate(tok, model, prompts)
        stats["infer_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        save_predictions(pred_path, eval_rows, raws)
        stats.update(summarize_predictions(pred_path))
        if save_adapter and setup != "fewshot":
            model.save_pretrained(DIRS["runs"] / f"{setup}_r{rank}_seed{seed}")
        print(f"  main accuracy {stats['main_acc']:.3f}, valid JSON {stats['valid_json']:.3f}, "
              f"hallucination {stats['halluc']:.3f}")
    except Exception as e:  # failed runs are logged, not hidden
        stats["status"] = "failed"
        stats["error"] = f"{type(e).__name__}: {e}"[:300]
        print("  FAILED:", stats["error"])
    finally:
        log_experiment(stats)
        model = tok = None
        cleanup()
    return stats


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def stage_select(args, train, val):
    """Choose the LoRA rank on VALIDATION data only."""
    ranks = [8] if args.smoke else [8, 32]
    results = {}
    run_one("fewshot", 0, "", train, val, args.epochs,
            DIRS["predictions"] / "val" / "fewshot_seed0.csv", "select", "val", False)
    for r in ranks:
        s = run_one("lora", 0, r, train, val, args.epochs,
                    DIRS["predictions"] / "val" / f"lora_r{r}_seed0.csv", "select", "val", False)
        if s["status"] == "ok":
            results[r] = s["main_acc"]
    if not results:
        raise SystemExit("All rank-selection runs failed; see logs/experiments.csv")
    best = sorted(results.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]  # tie -> smaller rank
    (DIRS["results"] / "selected_rank.json").write_text(
        json.dumps({"val_main_acc_by_rank": results, "selected_rank": best}, indent=2))
    print("val accuracy by rank:", results, "-> selected rank", best)
    return best


def stage_final(args, train, val, test, rank=None):
    """Evaluate every setup once on the held-out test set (validation slice in smoke mode)."""
    if rank is None:
        rank = json.loads((DIRS["results"] / "selected_rank.json").read_text())["selected_rank"]
    eval_rows, split = (val, "val_smoke") if args.smoke else (test, "test")
    seeds = [0] if args.smoke else [0, 1, 2]
    for s in seeds:
        run_one("fewshot", s, "", train, eval_rows, args.epochs,
                DIRS["predictions"] / f"fewshot_seed{s}.csv", "final", split, False)
    for s in seeds:
        run_one("lora", s, rank, train, eval_rows, args.epochs,
                DIRS["predictions"] / f"lora_seed{s}.csv", "final", split, True)
    for s in range(1 if args.smoke else args.qlora_seeds):
        run_one("qlora", s, rank, train, eval_rows, args.epochs,
                DIRS["predictions"] / f"qlora_seed{s}.csv", "final", split, True)


def stage_tokens(args, test):
    from transformers import AutoTokenizer
    import pandas as pd
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    rows = []
    for r in test:
        n_tok = len(tok(r["text"])["input_ids"])
        rows.append({"language": r["language"], "chars": len(r["text"]), "tokens": n_tok})
    df = pd.DataFrame(rows)
    g = df.groupby("language").agg(n=("tokens", "size"), mean_tokens=("tokens", "mean"),
                                   median_tokens=("tokens", "median"), mean_chars=("chars", "mean"))
    g["chars_per_token"] = g["mean_chars"] / g["mean_tokens"]
    g.round(2).to_csv(DIRS["results"] / "tokens_per_language.csv")
    print(g.round(2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = g["chars_per_token"].plot.bar(color="#2f6b9a", rot=0)
        ax.set_ylabel("characters per token (higher = cheaper)")
        ax.set_title("Tokenizer efficiency by complaint language")
        plt.tight_layout()
        plt.savefig(DIRS["results"] / "tokens_per_language.png", dpi=150)
        plt.close()
    except Exception as e:
        print("plot skipped:", e)


def stage_report(args, train):
    import pandas as pd
    pdir = DIRS["predictions"]
    setups = {"fewshot": "Few-shot", "lora": "LoRA", "qlora": "QLoRA"}
    per_setup, seeds_table = {}, []
    for key in setups:
        files = sorted(pdir.glob(f"{key}_seed*.csv"))
        if not files:
            continue
        dfs = [pd.read_csv(f, keep_default_na=False) for f in files]
        per_setup[key] = dfs
        for f, d in zip(files, dfs):
            sm = summarize_predictions(f)
            seeds_table.append({"setup": key, "seed": f.stem.split("seed")[-1], **sm})
    if not per_setup:
        print("no predictions found, nothing to report")
        return
    gold_df = per_setup[next(iter(per_setup))][0]

    # majority baseline: most frequent label per field in the TRAINING data
    maj = {k: max(ALLOWED[k], key=lambda v: sum(r[k] == v for r in train)) for k in FIELDS}
    maj_scores = np.array([np.mean([int(maj[k] == g) for k, g in
                                    zip(FIELDS, [row[f"gold_{k}"] for k in FIELDS])])
                           for _, row in gold_df.iterrows()])

    ex_scores = {k: np.mean([d["example_score"].values for d in v], axis=0)
                 for k, v in per_setup.items()}
    ex_scores["majority"] = maj_scores

    runs = pd.read_csv(DIRS["logs"] / "experiments.csv", keep_default_na=False)
    runs = runs[(runs["stage"] == "final") & (runs["status"] == "ok")]

    lines = ["# Results (auto-generated by `python src/pipeline.py report`)\n"]
    table = []
    for key, name in list(setups.items()) + [("majority", "Majority-label baseline")]:
        if key not in ex_scores:
            continue
        row = {"Setup": name}
        if key == "majority":
            m, lo, hi = bootstrap_mean(ex_scores[key])
            row.update({"Main metric (mean ± std over seeds)": f"{m:.3f}",
                        "95% CI (bootstrap over test complaints)": f"[{lo:.3f}, {hi:.3f}]"})
        else:
            per_seed = [d["example_score"].mean() for d in per_setup[key]]
            m, lo, hi = bootstrap_mean(ex_scores[key])
            sub = [d for d in per_setup[key]]
            spread = (f" ± {np.std(per_seed, ddof=1):.3f}" if len(per_seed) > 1 else " (1 seed)")
            row.update({
                "Main metric (mean ± std over seeds)": f"{np.mean(per_seed):.3f}{spread}",
                "95% CI (bootstrap over test complaints)": f"[{lo:.3f}, {hi:.3f}]",
                "Valid JSON": f"{np.mean([d['valid_json'].mean() for d in sub]):.3f}",
                "Hallucination rate": f"{np.mean([d['hallucination'].mean() for d in sub]):.3f}",
            })
            r = runs[runs["setup"] == key]
            if len(r):
                row["Trainable params"] = (f"{int(float(r['trainable_params'].iloc[0])):,}"
                                           if str(r["trainable_params"].iloc[0]) != "" else "0")
                row["Train time (s)"] = (f"{pd.to_numeric(r['train_time_s']).mean():.0f}"
                                         if str(r["train_time_s"].iloc[0]) != "" else "0")
                row["Peak GPU MB (train)"] = (f"{pd.to_numeric(r['train_peak_mb']).mean():.0f}"
                                              if str(r["train_peak_mb"].iloc[0]) != "" else "-")
                row["Peak GPU MB (inference)"] = f"{pd.to_numeric(r['infer_peak_mb']).mean():.0f}"
                row["Latency / request (s)"] = f"{pd.to_numeric(r['latency_s']).mean():.2f}"
        table.append(row)
    tdf = pd.DataFrame(table).fillna("-")
    tdf.to_csv(DIRS["results"] / "results_table.csv", index=False)
    lines += ["## Main table\n", tdf.to_markdown(index=False), "\n"]

    # field accuracy
    fa = pd.DataFrame(seeds_table).groupby("setup")[[f"acc_{k}" for k in FIELDS]].mean().round(3)
    lines += ["## Accuracy per field (mean over seeds)\n", fa.to_markdown(), "\n"]

    # paired bootstrap comparisons
    lines.append("## Paired bootstrap (same test complaints, 10,000 resamples)\n")
    pairs = [("lora", "fewshot", "LoRA − few-shot (MAIN COMPARISON)"),
             ("qlora", "lora", "QLoRA − LoRA"), ("lora", "majority", "LoRA − majority baseline")]
    for a, b, label in pairs:
        if a in ex_scores and b in ex_scores:
            d, lo, hi = paired_bootstrap(ex_scores[a], ex_scores[b])
            lines.append(f"- {label}: difference {d:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")

    # per-language results
    lang_rows = []
    for key in per_setup:
        for lang in ALLOWED["language"]:
            vals = [d[d["gold_language"] == lang]["example_score"].mean() for d in per_setup[key]]
            n = int((gold_df["gold_language"] == lang).sum())
            lang_rows.append({"setup": key, "language": lang, "n": n,
                              "main_acc": round(float(np.nanmean(vals)), 3)})
    ldf = pd.DataFrame(lang_rows).pivot(index="setup", columns="language", values="main_acc")
    ns = {l: int((gold_df["gold_language"] == l).sum()) for l in ALLOWED["language"]}
    lines += [f"## Main metric by complaint language (n: {ns})\n", ldf.to_markdown(), "\n"]

    # errors of the first LoRA seed, per language
    if "lora" in per_setup:
        d = per_setup["lora"][0]
        err = d[d["example_score"] < 1.0][["id", "language", "text", "raw_output", "example_score"]]
        err.to_csv(DIRS["results"] / "errors_lora_seed0.csv", index=False)
        lines.append(f"LoRA seed 0: {len(err)} of {len(d)} complaints have at least one wrong field "
                     f"(see results/errors_lora_seed0.csv).\n")

    (DIRS["results"] / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for key, name in setups.items():
            r = runs[runs["setup"] == key]
            if key not in ex_scores or not len(r):
                continue
            mem = pd.to_numeric(r["train_peak_mb"], errors="coerce").mean()
            mem = pd.to_numeric(r["infer_peak_mb"]).mean() if np.isnan(mem) else mem
            ax.scatter(mem, ex_scores[key].mean(), s=80)
            ax.annotate(name, (mem, ex_scores[key].mean()), textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel("peak GPU memory (MB; training, or inference for few-shot)")
        ax.set_ylabel("main metric (mean exact match)")
        ax.set_title("Quality vs compute cost")
        plt.tight_layout()
        plt.savefig(DIRS["results"] / "quality_vs_cost.png", dpi=150)
        plt.close()
    except Exception as e:
        print("plot skipped:", e)


def stage_demo(args):
    import torch
    from peft import PeftModel
    tok, model = load_model(quant=False, fp16=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    prompt = chat_prompt(tok, args.text)
    enc = tok([prompt], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "select", "final", "tokens", "report", "demo"])
    ap.add_argument("--smoke", action="store_true", help="tiny dry run, writes to *_smoke folders")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--qlora-seeds", type=int, default=1)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--text", default="Заказ не пришёл, где моя посылка?")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 1
    set_dirs("_smoke" if args.smoke else "")
    if args.stage == "demo":
        return stage_demo(args)
    train, val, test = load_data(args.smoke)
    if args.stage in ("all", "select", "final"):
        log_env()
    if args.stage in ("all", "select"):
        stage_select(args, train, val)
    if args.stage in ("all", "final"):
        stage_final(args, train, val, test)
    if args.stage in ("all", "tokens") and not args.smoke:
        stage_tokens(args, test)
    if args.stage in ("all", "report"):
        stage_report(args, train)


if __name__ == "__main__":
    main()
