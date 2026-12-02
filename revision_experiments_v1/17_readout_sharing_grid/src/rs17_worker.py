#!/usr/bin/env python3
"""Module 17: readout-sharing grid (5 models x 4 perturbation sources), corrected protocol.

Experiments (cell registry protocol/RS17_CELL_REGISTRY_v1.tsv):
  GATE  legacy protocol v1, letters, collection only: re-quantized checkpoint must reproduce
        frozen FP/Q behaviour (FP hard gate; Q = functional identity of the checkpoint).
  E2    fixed-choice prompts (PIQA, ARC-C, HellaSwag[:3000], SQuAD2[:3000]); only labels change:
        letters | sharedwords (5 fixed nouns, fixed order) | pool{5,20,80,200} (labels drawn per row
        from a fixed sub-pool of M single-token nouns). Decision = argmax over row candidates.
  E1    GSM8K teacher-forced positions, gold next token = single digit (digit) vs no digit
        (nondigit); full-vocabulary top-1. Only for tokenizers that split numbers into digits.
  O     open-vocabulary teacher-forced rows (GSM8K, LAMBADA, TriviaQA; first 3000 each).

Perturbations: gptq / awq (re-quantized frozen checkpoints), rtn (re-quantized, deterministic),
noise (FP weights + Gaussian noise whose per-Linear Frobenius norm equals the RTN error norm).

Protocol v2 (primary): real newlines in the fixed-choice template and add_special_tokens=True
(BOS for Llama/Mistral; nothing for Qwen). Protocol v1 = frozen legacy protocol (GATE only).

Numerics as Module 11/16: contiguous source-order blocks of 8, right padding, zero-patch replay
without hooks, in-place addition at active rows only.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("RR_ROOT", "/path/to/root"))
WS = ROOT / "workspace"
REV = WS / "revision_experiments_v1"
MOD = REV / "17_readout_sharing_grid"
REGISTRY_TSV = MOD / "protocol/RS17_CELL_REGISTRY_v1.tsv"
EVAL_SCORING = WS / "protocol/evaluation_scoring_v1.json"
EVAL_DATA = WS / "data/evaluation"
OV_FROZEN = WS / "open_vocab_v1/datasets/frozen"
FROZEN_BEHAVIOR_ROOT = {
    "gptq": WS / "outputs/phase1_mechanism_v1/collection",
    "awq": WS / "outputs/phase1_mechanism_awq_w4_v1/collection",
    "rtn": WS / "outputs/phase1_mechanism_rtn_w4_v1/collection",
}

SEED = 4242
BLOCK = 8
RHO = 0.95
RANKS = [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048]
RAND_SEEDS = [101, 211, 307]
LINCORR_RANKS = [16, 64, 256]
FULL_METHODS = ([f"rank{r}" for r in RANKS]
                + ["endpoint", "full_delta", "rank16_nm"]
                + [f"rand16_s{s}" for s in RAND_SEEDS]
                + ["readout_local", "lincorr_bias"]
                + [f"lincorr_r{r}" for r in LINCORR_RANKS])
SMOKE_METHODS = ["rank16", "endpoint", "full_delta", "rand16_s101", "readout_local",
                 "lincorr_bias", "lincorr_r16"]
NONFLIP_DAMAGE_ROWS = 1000

E1_PER_PROBLEM = 6
E1_MAX_ROWS = 8000
E2_TASK_ROWS = {"piqa": None, "arc_challenge": None, "hellaswag": 3000, "squad2_answerability": 3000}
O_TASK_ROWS = {"gsm8k": 3000, "lambada": 3000, "triviaqa": 3000}
SMOKE_ROWS_PER_TASK = 48
SMOKE_E1_ROWS = 200
POOL_SIZES = {"pool5": 5, "pool20": 20, "pool80": 80, "pool200": 200}
MIN_WORD_POOL = 200
LETTERS_REPLAY_BOUND = 0.015

# Common concrete English nouns; each tokenizer keeps those that are ONE token with a leading space.
WORD_CANDIDATES = """
apple river chair cloud table garden window horse mountain bread paper stone forest bottle candle
castle coffee dragon engine feather guitar hammer island jacket kettle ladder lemon magnet needle
ocean pencil planet rabbit rocket saddle spoon tiger tomato tunnel violin wagon wallet whale wizard
anchor arrow badge banana basket beach bell blanket bridge bucket butter button cabin camera carpet
carrot cat cave cherry circle clock coin comet copper corn cotton crown desert diamond dog door eagle
egg elbow falcon fence finger flag flower fork fox frog glass glove goat grape harbor hat honey jar
jewel kite knife lake lamp leaf lion lizard map marble meadow mirror monkey moon mouse nail nest onion
owl palace panda parrot peach pearl pepper piano pillow pipe plate pocket pond potato pumpkin puzzle
rainbow ribbon ring robot rope rose salt sand shell ship shoe snake soap sock star sugar sun swan sword
tent thread tooth tower towel train tree truck turtle umbrella valley vase wheel wolf wool zebra
airport album altar ankle apron arch attic avenue axe bag bakery balloon bamboo bandage bank barn
barrel bean bear bed bee beef belt bench berry bicycle bird biscuit blade boat bone book boot bowl box
brain branch brick broom brush bubble bull bus cable cake canal candy cannon canoe cap car card cart
castle cattle ceiling cell chain chalk cheese chess chicken chimney church cigar cinema clay cliff coal
coast coat collar comb cookie cord cottage couch cow crab crane cream cricket crow cup curtain cushion
dam deer desk dish doll dolphin donkey dove drum duck dust ear earth elephant envelope eye fabric farm
feast field fig film fish flute fog foot forest fountain frame fridge fruit fuel garage gate gem ghost
gift glacier globe gold grain grass gravel guard gun hair hall harp hawk heart helmet hill hive hook
horn hose hotel house ice ink iron ivory jam jeans jelly jet juice kangaroo key king kitchen knee knot
lace lamb lane laser lawn leather leg letter library lid lighthouse lily lime line lip lock log loop
machine mail mango mask mat meat medal melon metal milk mill mine mint mitten moss motor mud mug museum
music napkin neck net nose notebook nut oak oar oil olive orange orchard oven paint pan paper park pasta
path paw pea pear pen pie pig pin pine pirate pizza plane plant plum pole pool porch post pot powder
prince printer pump queen quilt radio raft rail rain rat razor reef rice rifle road rock roof room root
rug sail salad satellite sauce scarf school scissors screen sea seed sheep shelf shield shirt shop
shovel silk sink skirt sky sled slipper smoke snow sofa soil soup spider sponge spring square squirrel
stable stairs stamp statue steak steam steel stem stick stool storm stove straw street string submarine
suit sunflower swamp table tail tank tea teapot telephone temple thorn throne thumb ticket tile toast
toe toilet tongue torch toy tractor trail tray trophy trumpet tulip tire valve van vest village vine
volcano wall walnut wand wasp watch water wave wax web well whistle wig willow wind wine wing wire wolf
worm yard yarn yogurt
""".split()


# ----------------------------------------------------------------------------- utils
def stable_hash(text: str, seed: int = SEED) -> int:
    return int(hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()[:16], 16)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def save_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def save_torch(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def log(event: str, **kw) -> None:
    print(json.dumps({"event": event, "t": round(time.time(), 1), **kw}, default=str), flush=True)


def job_cells(job: int) -> list[dict]:
    with open(REGISTRY_TSV) as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if int(r["job"]) == job]
    if not rows:
        raise RuntimeError(f"no cells for job={job}")
    for r in rows:
        r["cell"], r["job"], r["layer"] = int(r["cell"]), int(r["job"]), int(r["layer"])
    keys = {(r["model_tag"], r["perturbation"], r["condition_id"]) for r in rows}
    if len(keys) != 1:
        raise RuntimeError(f"job {job} mixes models/perturbations: {keys}")
    return rows


def loader_quantizer(perturbation: str) -> str:
    return "rtn" if perturbation == "noise" else perturbation


def redirect_quantized_checkpoint(qreg: dict, condition_id: str) -> dict:
    """Frozen shards were deleted (2026-10-14): load the re-quantized copy produced by the
    unmodified frozen quantization script (same relative path under requant_checkpoints/)."""
    cond = next(x for x in qreg["conditions"] if x["condition_id"] == condition_id)
    frozen_dir = Path(cond["checkpoint_dir"])
    new_dir = MOD / "requant_checkpoints" / frozen_dir.relative_to(WS)
    man_path = new_dir.parent / "condition_manifest.json"
    if not (new_dir / "config.json").is_file() or not man_path.is_file():
        raise FileNotFoundError(f"re-quantized checkpoint missing: {new_dir}")
    man = json.loads(man_path.read_text())
    if man.get("condition_id") != condition_id:
        raise RuntimeError(f"re-quantized manifest condition mismatch for {condition_id}")
    status = str(man.get("status", man.get("completed", ""))).upper()
    if status not in ("PASS", "TRUE"):
        raise RuntimeError(f"re-quantized manifest not PASS for {condition_id}: {status}")
    cond["checkpoint_dir"] = str(new_dir)
    return {"source": "requantized", "checkpoint_dir": str(new_dir),
            "requant_job": man.get("slurm_job_id"), "gpu": man.get("cuda_device"),
            "source_code_sha256": man.get("source_code_sha256")}


def load_tokenizer(model_entry: dict):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_entry["fp_snapshot"], local_files_only=True,
                                        trust_remote_code=True, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def bos_prefix(tok, protocol: str) -> list[int]:
    if protocol == "v1":
        return []
    return [int(x) for x in tok("", add_special_tokens=True).input_ids]


def encode_prompt(tok, text: str, protocol: str) -> list[int]:
    return [int(x) for x in tok(text, add_special_tokens=(protocol == "v2")).input_ids]


def scoring_templates(protocol: str) -> dict:
    sc = json.loads(EVAL_SCORING.read_text())
    if protocol == "v2":
        # Frozen JSON stores a literal backslash-n; v2 uses real newlines.
        sc["prompt_templates"] = {k: v.replace("\\n", "\n") for k, v in sc["prompt_templates"].items()}
        sc["choice_format"] = sc["choice_format"].replace("\\n", "\n")
    return sc


# ----------------------------------------------------------------------------- rows
def digits_split_individually(tok) -> bool:
    for probe in (" 1234", " 905", " 2026 = 17 * 119"):
        ids = tok(probe, add_special_tokens=False).input_ids
        for t in ids:
            s = tok.decode([t]).strip()
            if any(ch.isdigit() for ch in s) and not (len(s) == 1 and s.isdigit()):
                return False
    return True


def build_e1_rows(tok, arm: str, smoke: bool, protocol: str) -> dict:
    import ov_common as ov
    if not digits_split_individually(tok):
        return {"not_applicable": "tokenizer does not split numbers into single digits"}
    pre = bos_prefix(tok, protocol)
    src = read_jsonl(OV_FROZEN / "gsm8k.jsonl")
    problems, seen = [], set()
    for r in src:
        if r["source_id"] not in seen:
            seen.add(r["source_id"])
            problems.append((r["source_id"], r["full_text"]))
    marker = "\nAnswer:"
    cand = {"digit": [], "nondigit": []}
    special = set(tok.all_special_ids)
    for pi, (sid, text) in enumerate(problems):
        sol_start = text.index(marker) + len(marker)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        per = {"digit": [], "nondigit": []}
        for t in range(1, len(ids)):
            st, en = offs[t]
            if en <= st or st < sol_start or ids[t] in special:
                continue
            s = tok.decode([ids[t]])
            core = s.strip()
            if not core:
                continue
            if len(core) == 1 and core in "0123456789":
                per["digit"].append(t)
            elif not any(ch.isdigit() for ch in s):
                per["nondigit"].append(t)
        for a in per:
            ranked = sorted(per[a], key=lambda t: stable_hash(f"e1pos|{a}|{sid}|{t}"))
            for t in ranked[:E1_PER_PROBLEM]:
                cand[a].append((pi, sid, t, ids))
    n_arm = min(E1_MAX_ROWS, len(cand["digit"]), len(cand["nondigit"]))
    chosen = sorted(cand[arm], key=lambda x: stable_hash(f"e1sel|{arm}|{x[1]}|{x[2]}"))[:n_arm]
    chosen.sort(key=lambda x: (x[0], x[2]))
    if smoke:
        chosen = chosen[:SMOKE_E1_ROWS]
    rows = [{"row_id": f"gsm8k__{sid}__tok{t:04d}", "task": "gsm8k", "fold": int(ov.analysis_fold("gsm8k", sid)),
             "tokens": pre + [int(x) for x in ids[:t]], "target": int(ids[t])}
            for pi, sid, t, ids in chosen]
    return {"rows": rows, "segments": [("gsm8k", 0, len(rows))], "decision": "full_vocab",
            "stats": {"problems": len(problems), "digit_candidates": len(cand["digit"]),
                      "nondigit_candidates": len(cand["nondigit"]), "rows_per_arm": n_arm, "bos_prefix": pre}}


def build_o_rows(tok, model_tag: str, smoke: bool, protocol: str) -> dict:
    pre = bos_prefix(tok, protocol)
    rows, segments, drift = [], [], 0
    for task, cap in O_TASK_ROWS.items():
        data = read_jsonl(OV_FROZEN / f"{task}.jsonl")
        data = data[:SMOKE_ROWS_PER_TASK] if smoke else data[:cap]
        start = len(rows)
        cache = {}
        for r in data:
            mt = r["model_tokens"][model_tag]
            if r["full_text"] not in cache:
                cache[r["full_text"]] = tok(r["full_text"], add_special_tokens=False).input_ids
            ids = cache[r["full_text"]]
            n = int(mt["context_token_count"])
            if int(ids[n]) != int(mt["target_token_id"]):
                drift += 1
                continue
            rows.append({"row_id": r["id"], "task": task, "fold": int(r["fold"]),
                         "tokens": pre + [int(x) for x in ids[:n]], "target": int(ids[n])})
        segments.append((task, start, len(rows)))
    if drift:
        raise RuntimeError(f"tokenizer drift vs frozen open-vocab rows: {drift}")
    return {"rows": rows, "segments": segments, "decision": "full_vocab",
            "stats": {"rows": len(rows), "bos_prefix": pre}}


def word_pool(tok) -> list[tuple[str, int]]:
    pool, seen_w, seen_id = [], set(), set()
    for w in WORD_CANDIDATES:
        if w in seen_w:
            continue
        seen_w.add(w)
        ids = tok(" " + w, add_special_tokens=False).input_ids
        if len(ids) == 1 and int(ids[0]) not in seen_id:
            seen_id.add(int(ids[0]))
            pool.append((w, int(ids[0])))
    # fixed, model-specific order for sub-pools
    pool.sort(key=lambda x: stable_hash(f"poolorder|{x[0]}"))
    return pool


def letter_ids(tok, model_entry) -> list[int]:
    lm = json.loads(Path(model_entry["choice_label_manifest"]).read_text())
    out = []
    for lab in "ABCDEFGHIJKLM":
        ids = tok(" " + lab, add_special_tokens=False).input_ids
        if len(ids) != 1 or int(ids[0]) != int(lm["label_tokens"][lab]):
            raise RuntimeError(f"label token drift {lab}: {ids}")
        out.append(int(ids[0]))
    return out


def build_prompt(row: dict, scoring: dict, labels: list[str]) -> str:
    opts = list(row["options"])
    choices = "\n".join(scoring["choice_format"].format(label=labels[i], option=str(o))
                        for i, o in enumerate(opts))
    if row["dataset"] == "hellaswag":
        return scoring["prompt_templates"]["hellaswag"].format(stem=row["stem"], choices=choices)
    ctx = row.get("context")
    if ctx is not None and str(ctx) != "":
        return scoring["prompt_templates"]["with_context"].format(context=ctx, stem=row["stem"], choices=choices)
    return scoring["prompt_templates"]["default"].format(stem=row["stem"], choices=choices)


def build_e2_rows(tok, model_entry, model_tag: str, arm: str, smoke: bool, protocol: str, pipe) -> dict:
    scoring = scoring_templates(protocol)
    letters = list("ABCDEFGHIJKLM")
    lids = letter_ids(tok, model_entry)
    pool = word_pool(tok)
    if arm != "letters" and len(pool) < MIN_WORD_POOL:
        raise RuntimeError(f"word pool too small: {len(pool)} < {MIN_WORD_POOL}")
    shared = pool[:5]
    rows, segments = [], []
    for task, cap in E2_TASK_ROWS.items():
        data = read_jsonl(EVAL_DATA / task / "data.jsonl")
        if cap is not None:
            data = data[:cap]
        if smoke:
            data = data[:SMOKE_ROWS_PER_TASK]
        start = len(rows)
        for r in data:
            m = len(r["options"])
            if m > 5:
                raise RuntimeError(f"unexpected option count {m} in {task}")
            if arm == "letters":
                labs, cids = letters[:m], lids[:m]
            elif arm == "sharedwords":
                labs, cids = [w for w, _ in shared[:m]], [i for _, i in shared[:m]]
            elif arm in POOL_SIZES:
                sub = pool[:POOL_SIZES[arm]]
                rng = np.random.default_rng(stable_hash(f"rowlabels|{arm}|{model_tag}|{task}|{r['id']}"))
                pick = rng.choice(len(sub), size=m, replace=False)
                labs, cids = [sub[j][0] for j in pick], [sub[j][1] for j in pick]
            else:
                raise RuntimeError(arm)
            if protocol == "v1" and arm == "letters":
                prompt = pipe.build_prompt(r, json.loads(EVAL_SCORING.read_text()))
            else:
                prompt = build_prompt(r, scoring, labs)
            gold = r.get("gold_idx", r.get("label"))
            rows.append({"row_id": r["id"], "task": task, "fold": int(r["fold"]),
                         "tokens": encode_prompt(tok, prompt, protocol),
                         "cand_ids": [int(x) for x in cids], "gold": None if gold is None else int(gold)})
        segments.append((task, start, len(rows)))
    return {"rows": rows, "segments": segments, "decision": "candidates",
            "stats": {"word_pool_size": len(pool), "shared_words": [w for w, _ in shared],
                      "rows": len(rows), "bos_prefix": bos_prefix(tok, protocol)}}


# ----------------------------------------------------------------------------- models
def model_device(model):
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    raise RuntimeError("no device")


def freeze_params(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def make_noise_model_inplace(fp_model, rtn_model, pipe, model_tag: str) -> dict:
    """Turn the loaded RTN model into FP + Gaussian noise with per-Linear ||E||_F = ||W_rtn - W_fp||_F."""
    import torch.nn as nn
    fb, rb = pipe.get_transformer_layers(fp_model), pipe.get_transformer_layers(rtn_model)
    n, ratio = 0, []
    for li, (bf, br) in enumerate(zip(fb, rb)):
        rmods = dict(br.named_modules())
        for name, mf in bf.named_modules():
            if not isinstance(mf, nn.Linear) or mf.weight is None:
                continue
            wr = rmods[name].weight
            wf = mf.weight
            err_norm = (wr.float() - wf.float()).norm()
            g = torch.Generator(device=wr.device)
            g.manual_seed(stable_hash(f"noise|{model_tag}|{li}|{name}") % (2 ** 62))
            e = torch.randn(wr.shape, generator=g, device=wr.device, dtype=torch.float32)
            e.mul_(err_norm / e.norm())
            wr.copy_((wf.float() + e).to(wr.dtype))
            n += 1
            ratio.append(float(err_norm / wf.float().norm()))
    return {"linears": n, "rel_norm_mean": float(np.mean(ratio)), "rel_norm_max": float(np.max(ratio))}


def load_models(perturbation: str, qreg: dict, target: dict, causal, pipe, model_tag: str):
    fp_model, q_model, _tok, _m, _c = causal.load_models(qreg, target)
    info = {}
    if perturbation == "noise":
        info = make_noise_model_inplace(fp_model, q_model, pipe, model_tag)
    for mdl in (fp_model, q_model):
        mdl.eval()
        freeze_params(mdl)
        try:
            mdl.config.use_cache = False
        except Exception:
            pass
    return fp_model, q_model, info


# ----------------------------------------------------------------------------- forward
def decide(logits: torch.Tensor, rows: list[dict], decision: str):
    if decision == "full_vocab":
        v, i = torch.topk(logits.float(), k=2, dim=-1)
        return i[:, 0].cpu().to(torch.int64), (v[:, 0] - v[:, 1]).cpu().float()
    preds, margins = [], []
    for b, r in enumerate(rows):
        c = logits[b, torch.tensor(r["cand_ids"], device=logits.device)].float()
        preds.append(int(torch.argmax(c)))
        tv = torch.topk(c, 2).values
        margins.append(float(tv[0] - tv[1]))
    return torch.tensor(preds, dtype=torch.int64), torch.tensor(margins, dtype=torch.float32)


def run_block(model, layer_mod, rows, patches, pad_id, decision, capture=False):
    import ov_common as ov
    dev = model_device(model)
    ids, mask, pos = ov.pad_batch([r["tokens"] for r in rows], pad_id, dev)
    ar = torch.arange(len(rows), device=dev)
    handles, cap = [], {}
    active = patches is not None and bool((patches != 0).any())
    if capture and active:
        raise RuntimeError("capture with active patch is not allowed")
    if capture:
        def chook(_m, a, k):
            x = a[0] if a else k["hidden_states"]
            cap["h"] = x[ar, pos, :].detach().to("cpu", dtype=torch.float16).contiguous()
            return None
        handles.append(layer_mod.register_forward_pre_hook(chook, with_kwargs=True))
    if active:
        act = torch.nonzero((patches != 0).any(dim=1), as_tuple=False).flatten()
        act_d = act.to(dev)
        ap = patches.index_select(0, act)

        def phook(_m, a, k):
            x = a[0] if a else k["hidden_states"]
            p_ = pos.index_select(0, act_d)
            x[act_d, p_, :] = x[act_d, p_, :] + ap.to(device=x.device, dtype=x.dtype)
            return None
        handles.append(layer_mod.register_forward_pre_hook(phook, with_kwargs=True))
    try:
        with torch.inference_mode():
            out = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            pred, margin = decide(out.logits[ar, pos, :], rows, decision)
    finally:
        for h in handles:
            h.remove()
    return pred, margin, cap.get("h")


def readout_grads_block(model, layer_mod, rows, cand_lists, pad_id):
    """Per-row gradients at the patch site of logit differences z_c - z_{c0} for each row's
    candidate list (K_b - 1 directions). Returns list of [K_b-1, d] float32 CPU tensors."""
    import ov_common as ov
    dev = model_device(model)
    ids, mask, pos = ov.pad_batch([r["tokens"] for r in rows], pad_id, dev)
    ar = torch.arange(len(rows), device=dev)
    holder = {}

    def ghook(_m, a, k):
        x = a[0] if a else k["hidden_states"]
        leaf = x[ar, pos, :].detach().clone().requires_grad_(True)
        x2 = x.detach().clone()
        x2[ar, pos, :] = leaf
        holder["leaf"] = leaf
        if a:
            return (x2,) + tuple(a[1:]), k
        k = dict(k)
        k["hidden_states"] = x2
        return a, k
    h = layer_mod.register_forward_pre_hook(ghook, with_kwargs=True)
    try:
        with torch.enable_grad():
            out = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
            z = out.logits[ar, pos, :].float()
            leaf = holder["leaf"]
            kmax = max(len(c) for c in cand_lists)
            grads = [[] for _ in rows]
            for j in range(1, kmax):
                terms = [z[b, c[j]] - z[b, c[0]] for b, c in enumerate(cand_lists) if len(c) > j]
                if not terms:
                    break
                g, = torch.autograd.grad(torch.stack(terms).sum(), leaf, retain_graph=j < kmax - 1)
                for b, c in enumerate(cand_lists):
                    if len(c) > j:
                        grads[b].append(g[b].detach().float().cpu())
    finally:
        h.remove()
    return [torch.stack(g) if g else torch.zeros((0, leaf.shape[1])) for g in grads]


def blocks_of(segments):
    out = []
    for _task, s, e in segments:
        for b in range(s, e, BLOCK):
            out.append((b, min(e, b + BLOCK)))
    return out


def block_index(rs):
    where = {}
    for s, e in blocks_of(rs["segments"]):
        for g in range(s, e):
            where[g] = (s, e)
    return where


def collect(model, layer_mod, rs, pad_id, tag):
    rows, n = rs["rows"], len(rs["rows"])
    preds = torch.empty(n, dtype=torch.int64)
    margins = torch.empty(n, dtype=torch.float32)
    states = None
    blocks = blocks_of(rs["segments"])
    for bi, (s, e) in enumerate(blocks):
        p, m, h = run_block(model, layer_mod, rows[s:e], None, pad_id, rs["decision"], capture=True)
        if states is None:
            states = torch.empty((n, h.shape[1]), dtype=torch.float16)
        preds[s:e], margins[s:e], states[s:e] = p, m, h
        if bi % 250 == 0:
            log("collect_progress", side=tag, block=bi, blocks=len(blocks))
    return {"pred": preds, "margin": margins, "states": states}


def replay_subset(model, layer_mod, rs, idx, P, pad_id):
    rows, where = rs["rows"], block_index(rs)
    groups = {}
    for k, g in enumerate(idx):
        groups.setdefault(where[g], []).append((k, g))
    out = torch.full((len(idx),), -1, dtype=torch.int64)
    d = P.shape[1]
    for (s, e), members in sorted(groups.items()):
        patch = torch.zeros((e - s, d), dtype=torch.float32)
        for k, g in members:
            patch[g - s] = P[k]
        pred, _m, _h = run_block(model, layer_mod, rows[s:e], patch, pad_id, rs["decision"])
        for k, g in members:
            out[k] = pred[g - s]
    return out


def readout_grads_subset(model, layer_mod, rs, idx, cand_lists, pad_id):
    rows, where = rs["rows"], block_index(rs)
    groups = {}
    for k, g in enumerate(idx):
        groups.setdefault(where[g], []).append((k, g))
    out = [None] * len(idx)
    for (s, e), members in sorted(groups.items()):
        sub_rows = [rows[g] for _k, g in members]
        sub_c = [cand_lists[k] for k, _g in members]
        # gradients are per-row and padding-independent; evaluate the members as their own batch
        gs = readout_grads_block(model, layer_mod, sub_rows, sub_c, pad_id)
        for (k, _g), gg in zip(members, gs):
            out[k] = gg
    return out


# ----------------------------------------------------------------------------- bases / methods
def fit_bases(fp_states, rows, device):
    tasks = sorted({r["task"] for r in rows})
    folds = np.array([r["fold"] for r in rows])
    task_arr = np.array([r["task"] for r in rows])
    out = {}
    for f in range(5):
        scaled = []
        for t in tasks:
            sel = np.nonzero((folds != f) & (task_arr == t))[0]
            x = fp_states[sel].float().to(device)
            z = x - x.mean(0)
            scaled.append(z / math.sqrt(float(z.shape[0])))
        pooled = torch.cat(scaled, 0)
        _u, s, vh = torch.linalg.svd(pooled, full_matrices=False)
        var = s.square()
        cum = torch.cumsum(var, 0) / var.sum()
        k = int(torch.searchsorted(cum, torch.tensor(RHO, device=cum.device, dtype=cum.dtype)).item()) + 1
        k = max(1, min(k, int(vh.shape[0])))
        out[f] = {"basis": vh[:k].T.contiguous().float().cpu(), "endpoint_rank": k,
                  "n_train": int(pooled.shape[0]),
                  "var_fraction_top16": float((var[:16].sum() / var.sum()).cpu()),
                  "top_var_fraction": [float(x) for x in (var[:32] / var.sum()).cpu()]}
        del pooled, _u, s, vh
        torch.cuda.empty_cache()
    return out


def fit_lincorr(src_states, dst_states, rows, device, direction: str):
    """Cross-fitted affine reduced-rank ridge map: delta_hat = mu_y + (x - mu_x) B_r,
    x = source-side state, y = dst - src. Fitted per fold on the other folds' rows (all rows)."""
    folds = np.array([r["fold"] for r in rows])
    out = {}
    for f in range(5):
        sel = np.nonzero(folds != f)[0]
        X = src_states[sel].float().to(device)
        Y = dst_states[sel].float().to(device) - X
        mx, my = X.mean(0), Y.mean(0)
        Xc, Yc = X - mx, Y - my
        G = Xc.T @ Xc
        lam = 1e-2 * torch.trace(G) / G.shape[0]
        B = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=device), Xc.T @ Yc)
        _u, _s, vh = torch.linalg.svd(Xc @ B, full_matrices=False)
        maps = {}
        for r in LINCORR_RANKS:
            Vr = vh[:r].T
            maps[r] = (B @ Vr @ Vr.T).float().cpu()
        out[f] = {"mx": mx.cpu(), "my": my.cpu(), "maps": maps, "lambda": float(lam)}
        del X, Y, Xc, Yc, G, B, _u, _s, vh
        torch.cuda.empty_cache()
    return out


def random_rotation(k, seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(k, k, generator=g, dtype=torch.float64))
    return q.float()


def method_patches(method, deltas, src_states, folds, bases, layer, lin, grads):
    n, d = deltas.shape
    P = torch.zeros((n, d), dtype=torch.float32)
    elig = torch.zeros(n, dtype=torch.bool)
    rot_cache = {}
    for i in range(n):
        f = folds[i]
        B, k = bases[f]["basis"], bases[f]["endpoint_rank"]
        x = deltas[i].float()

        def proj(Bm):
            return Bm @ (Bm.T @ x)
        if method == "full_delta":
            P[i], elig[i] = x, True
        elif method == "endpoint":
            P[i], elig[i] = proj(B), True
        elif method.startswith("rank"):
            r = int(method.replace("rank", "").replace("_nm", ""))
            if k < r:
                continue
            p = proj(B[:, :r])
            if method.endswith("_nm"):
                tn, pn = float(proj(B).norm()), float(p.norm())
                p = p * (tn / pn) if pn > 1e-12 else torch.zeros_like(p)
            P[i], elig[i] = p, True
        elif method.startswith("rand16_s"):
            if k < 16:
                continue
            seed = int(method.split("_s")[1])
            if (f, seed) not in rot_cache:
                R = random_rotation(k, 4242000 + layer * 10000 + f * 100 + seed)
                rot_cache[(f, seed)] = (B @ R[:, :16]).contiguous()
            p = proj(rot_cache[(f, seed)])
            tn, pn = float(proj(B[:, :16]).norm()), float(p.norm())
            P[i] = p * (tn / pn) if pn > 1e-12 else torch.zeros_like(p)
            elig[i] = True
        elif method == "readout_local":
            G = grads[i]
            if G is None or G.shape[0] == 0:
                continue
            Q, _ = torch.linalg.qr(G.T.double())
            Q = Q.float()
            P[i], elig[i] = Q @ (Q.T @ x), True
        elif method.startswith("lincorr"):
            L = lin[f]
            xs = src_states[i].float()
            if method == "lincorr_bias":
                P[i] = L["my"]
            else:
                r = int(method.replace("lincorr_r", ""))
                P[i] = L["my"] + (xs - L["mx"]) @ L["maps"][r]
            elig[i] = True
        else:
            raise RuntimeError(method)
    return P, elig


# ----------------------------------------------------------------------------- gates
def gate_letters_reproduction(rs, fp_pred, q_pred, model_tag, perturbation, condition_id):
    root = FROZEN_BEHAVIOR_ROOT[perturbation]
    rep = {}
    for side, pred, tid in (("fp", fp_pred, f"fp__{model_tag}"), ("q", q_pred, f"q__{condition_id}")):
        frozen = {}
        for task, _s, _e in rs["segments"]:
            for j in read_jsonl(root / tid / task / "behavior.jsonl"):
                frozen[(task, j["id"])] = int(j["pred_idx"])
        exp = np.array([frozen[(r["task"], r["row_id"])] for r in rs["rows"]])
        mm = int((exp != pred.numpy()).sum())
        rep[side] = {"rows": int(len(exp)), "mismatch": mm, "mismatch_fraction": mm / max(1, len(exp))}
    rep["bound"] = LETTERS_REPLAY_BOUND
    rep["fp_pass"] = rep["fp"]["mismatch_fraction"] <= LETTERS_REPLAY_BOUND
    rep["q_functionally_identical"] = rep["q"]["mismatch_fraction"] <= LETTERS_REPLAY_BOUND
    rep["pass"] = rep["fp_pass"]
    return rep


def gate_zero_patch(model, layer_mod, rs, base_pred, pad_id, flips, tag, d):
    folds = [r["fold"] for r in rs["rows"]]
    first = {}
    for i, f in enumerate(folds):
        first.setdefault(f, i)
    sent = sorted(set(first.values()) | set(int(x) for x in flips[:8]))
    got = replay_subset(model, layer_mod, rs, sent, torch.zeros((len(sent), d)), pad_id).numpy()
    bad = int((got != base_pred.numpy()[sent]).sum())
    if bad:
        raise RuntimeError(f"zero-patch identity failed {tag}: {bad}/{len(sent)}")
    return {"rows": len(sent), "mismatch": 0}


# ----------------------------------------------------------------------------- gradient check
def logit_gap(model, layer_mod, rows, patches, pad_id, pairs):
    """z[c1]-z[c0] at the decision position after adding `patches` at the site (rows = own batch)."""
    import ov_common as ov
    dev = model_device(model)
    ids, mask, pos = ov.pad_batch([r["tokens"] for r in rows], pad_id, dev)
    ar = torch.arange(len(rows), device=dev)

    def phook(_m, a, k):
        x = a[0] if a else k["hidden_states"]
        x[ar, pos, :] = x[ar, pos, :] + patches.to(device=x.device, dtype=x.dtype)
        return None
    h = layer_mod.register_forward_pre_hook(phook, with_kwargs=True)
    try:
        with torch.inference_mode():
            z = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True).logits[ar, pos, :].float()
    finally:
        h.remove()
    return torch.stack([z[b, c1] - z[b, c0] for b, (c1, c0) in enumerate(pairs)]).cpu()


def gradient_is_faithful(model, layer_mod, rs, idx, cand_lists, grads, deltas, pad_id, n_check=6):
    """Directional finite-difference check of site gradients (guards against quantized kernels
    that silently drop the autograd path). Step = 0.25*||delta|| along the gradient direction."""
    rows = rs["rows"]
    use = [k for k in range(len(idx)) if grads[k] is not None and grads[k].shape[0] > 0][:n_check]
    if not use:
        return False, []
    sub = [rows[idx[k]] for k in use]
    pairs = [(cand_lists[k][1], cand_lists[k][0]) for k in use]
    g = torch.stack([grads[k][0] for k in use])
    step = 0.25 * deltas[use].norm(dim=1, keepdim=True).clamp_min(1e-3)
    v = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12) * step
    base = logit_gap(model, layer_mod, sub, torch.zeros_like(v), pad_id, pairs)
    plus = logit_gap(model, layer_mod, sub, v, pad_id, pairs)
    minus = logit_gap(model, layer_mod, sub, -v, pad_id, pairs)
    actual = (plus - minus) / 2
    pred = (g * v).sum(1)
    ratio = (actual / pred.clamp_min(1e-6)).tolist()
    ok = sum(0.5 <= r <= 2.0 for r in ratio) >= math.ceil(0.67 * len(ratio))
    _ = base
    return ok, ratio


# ----------------------------------------------------------------------------- per-cell analysis
def flip_candidates(rs, flips, fp_pred, q_pred):
    rows = rs["rows"]
    if rs["decision"] == "candidates":
        def order(i, first):
            c = rows[i]["cand_ids"]
            return [c[first]] + [x for j, x in enumerate(c) if j != first]
        return ([order(i, int(q_pred[i])) for i in flips], [order(i, int(fp_pred[i])) for i in flips])
    return ([[int(q_pred[i]), int(fp_pred[i])] for i in flips],
            [[int(fp_pred[i]), int(q_pred[i])] for i in flips])


def run_cell(cell, rs, stage, fp_model, q_model, pipe, tok, qckpt, noise_info, out):
    smoke = stage != "full"
    rows, exp, layer = rs["rows"], cell["experiment"], cell["layer"]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    fp_layer = pipe.get_transformer_layers(fp_model)[layer]
    q_layer = pipe.get_transformer_layers(q_model)[layer]
    fc = collect(fp_model, fp_layer, rs, pad_id, "fp")
    qc = collect(q_model, q_layer, rs, pad_id, "q")
    d = int(fc["states"].shape[1])
    fp_pred, q_pred = fc["pred"], qc["pred"]
    flips = torch.nonzero(fp_pred != q_pred, as_tuple=False).flatten().tolist()
    acc = {}
    if rs["decision"] == "full_vocab":
        tgt = torch.tensor([r["target"] for r in rows])
        acc = {"fp_exact": float((fp_pred == tgt).float().mean()), "q_exact": float((q_pred == tgt).float().mean())}
    elif all(r["gold"] is not None for r in rows):
        g = torch.tensor([r["gold"] for r in rows])
        acc = {"fp_acc": float((fp_pred == g).float().mean()), "q_acc": float((q_pred == g).float().mean())}
    log("collected", cell=cell["cell"], rows=len(rows), flips=len(flips), flip_rate=len(flips) / len(rows), acc=acc)
    base = {**cell, "stage": stage, "rows": len(rows), "flips": len(flips), "flip_rate": len(flips) / len(rows),
            "accuracy": acc, "rows_stats": rs["stats"], "quantized_checkpoint": qckpt, "noise_info": noise_info}

    if exp == "GATE":
        if cell["perturbation"] not in FROZEN_BEHAVIOR_ROOT or cell["protocol"] != "v1" or cell["arm"] != "letters":
            raise RuntimeError("GATE cell misconfigured")
        gate = gate_letters_reproduction(rs, fp_pred, q_pred, cell["model_tag"], cell["perturbation"], cell["condition_id"])
        log("gate_letters_reproduction", cell=cell["cell"], **gate)
        save_json(out / "summary.json", {**base, "gates": {"letters_reproduction": gate}, "status": "PASS" if gate["pass"] else "FAIL"})
        if not gate["pass"]:
            raise RuntimeError("GATE: FP behaviour not reproduced (code/protocol error)")
        return

    gates = {"zero_patch_q": gate_zero_patch(q_model, q_layer, rs, q_pred, pad_id, flips, "Q", d),
             "zero_patch_fp": gate_zero_patch(fp_model, fp_layer, rs, fp_pred, pad_id, flips, "FP", d)}
    dev = torch.device("cuda:0")
    bases = fit_bases(fc["states"], rows, dev)
    lin_f = fit_lincorr(qc["states"], fc["states"], rows, dev, "forward")
    lin_r = fit_lincorr(fc["states"], qc["states"], rows, dev, "reverse")
    log("bases", cell=cell["cell"], endpoint_ranks={f: bases[f]["endpoint_rank"] for f in bases},
        var_top16={f: round(bases[f]["var_fraction_top16"], 4) for f in bases})

    methods = SMOKE_METHODS if smoke else FULL_METHODS
    folds = [rows[i]["fold"] for i in flips]
    deltas = fc["states"][flips].float() - qc["states"][flips].float()
    cand_q, cand_f = flip_candidates(rs, flips, fp_pred, q_pred)
    gq = gf = [None] * len(flips)
    grad_info = {}
    if "readout_local" in methods and flips:
        for side, mdl, lay, cl, sgn in (("q", q_model, q_layer, cand_q, 1.0), ("fp", fp_model, fp_layer, cand_f, -1.0)):
            src, g, ratio = "own_model", None, None
            try:
                g = readout_grads_subset(mdl, lay, rs, flips, cl, pad_id)
                ok, ratio = gradient_is_faithful(mdl, lay, rs, flips, cl, g, sgn * deltas, pad_id)
                if not ok:
                    raise RuntimeError(f"finite-difference check failed: {ratio}")
            except Exception as e:
                log("readout_grad_fallback", cell=cell["cell"], side=side, error=f"{type(e).__name__}: {str(e)[:300]}")
                g = readout_grads_subset(fp_model, fp_layer, rs, flips, cl, pad_id)
                src = "fp_model"
            grad_info[side] = {"source": src, "fd_ratio": ratio}
            if side == "q":
                gq = g
            else:
                gf = g
        log("readout_grads", cell=cell["cell"], **grad_info)

    nf, M = len(flips), len(methods)
    qout = torch.full((nf, M), -1, dtype=torch.int64)
    fout = torch.full((nf, M), -1, dtype=torch.int64)
    elig = torch.zeros((nf, M), dtype=torch.bool)
    pnorm = torch.full((nf, M), float("nan"))
    for j, meth in enumerate(methods):
        Pq, el = method_patches(meth, deltas, qc["states"][flips], folds, bases, layer, lin_f, gq)
        Pf, el_f = method_patches(meth, -deltas, fc["states"][flips], folds, bases, layer, lin_r, gf)
        el = el & el_f
        elig[:, j], pnorm[:, j] = el, Pq.norm(dim=1)
        if nf:
            qout[:, j] = replay_subset(q_model, q_layer, rs, flips, Pq, pad_id)
            fout[:, j] = replay_subset(fp_model, fp_layer, rs, flips, Pf, pad_id)
        ne = max(1, int(el.sum()))
        log("method_done", cell=cell["cell"], method=meth, eligible=int(el.sum()),
            forward=float(((qout[:, j] == fp_pred[flips]) & el).sum() / ne),
            reverse=float(((fout[:, j] == q_pred[flips]) & el).sum() / ne))

    flipset = set(flips)
    nonflip = sorted([i for i in range(len(rows)) if i not in flipset],
                     key=lambda i: stable_hash(f"nonflip|{rows[i]['row_id']}"))[:NONFLIP_DAMAGE_ROWS]
    damage = {}
    if nonflip:
        nfolds = [rows[i]["fold"] for i in nonflip]
        zeros = torch.zeros((len(nonflip), d))
        for meth in [m for m in methods if m.startswith("lincorr")]:
            Pq, _ = method_patches(meth, zeros, qc["states"][nonflip], nfolds, bases, layer, lin_f, None)
            got = replay_subset(q_model, q_layer, rs, nonflip, Pq, pad_id)
            damage[meth] = float((got != q_pred[nonflip]).float().mean())
        log("nonflip_damage", cell=cell["cell"], rows=len(nonflip), **damage)

    payload = {
        "format": "rs17_causal_v1", **base,
        "row_ids": [r["row_id"] for r in rows], "tasks": [r["task"] for r in rows],
        "folds": [r["fold"] for r in rows], "targets": [r.get("target") for r in rows],
        "golds": [r.get("gold") for r in rows], "cand_ids": [r.get("cand_ids") for r in rows],
        "fp_pred": fp_pred, "q_pred": q_pred, "fp_margin": fc["margin"], "q_margin": qc["margin"],
        "flip_row_indices": torch.tensor(flips, dtype=torch.int64),
        "method_names": methods, "method_eligible": elig,
        "q_patched_pred": qout, "fp_patched_pred": fout, "patch_norm": pnorm,
        "delta_norm": deltas.norm(dim=1) if nf else torch.zeros(0),
        "nonflip_damage": damage, "nonflip_rows": len(nonflip),
        "endpoint_rank_by_fold": {f: bases[f]["endpoint_rank"] for f in bases},
        "var_fraction_top16_by_fold": {f: bases[f]["var_fraction_top16"] for f in bases},
        "top_var_fraction_by_fold": {f: bases[f]["top_var_fraction"] for f in bases},
        "readout_grad": grad_info, "lincorr_lambda": {f: lin_f[f]["lambda"] for f in lin_f}, "gates": gates,
    }
    save_torch(out / "causal.pt", payload)
    save_torch(out / "collection_states.pt", {"row_ids": payload["row_ids"],
                                              "fp_states": fc["states"], "q_states": qc["states"]})
    save_torch(out / "bases.pt", {f: {"basis": bases[f]["basis"].half(), "endpoint_rank": bases[f]["endpoint_rank"]}
                                  for f in bases})
    e, r16 = methods.index("endpoint"), methods.index("rank16")
    fwd = (qout == fp_pred[flips][:, None]) & elig if nf else torch.zeros((0, M), dtype=torch.bool)
    rate = fwd.float().sum(0) / elig.float().sum(0).clamp_min(1)
    summary = {**base, "status": "PASS", "endpoint_forward": float(rate[e]), "rank16_forward": float(rate[r16]),
               "coverage16_forward": float(rate[r16] / rate[e]) if rate[e] > 0 else None,
               "per_method_forward": {m: float(rate[j]) for j, m in enumerate(methods)},
               "nonflip_damage": damage, "readout_grad": grad_info,
               "causal_sha256": sha256_file(out / "causal.pt"), "gates": gates}
    save_json(out / "summary.json", summary)
    log("cell_summary", **{k: v for k, v in summary.items() if k not in ("per_method_forward", "rows_stats")})
    del fc, qc
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- main
def cell_out(cell, stage):
    return (MOD / ("smoke" if stage != "full" else "full") / cell["experiment"] / cell["arm"]
            / cell["protocol"] / cell["perturbation"] / cell["model_tag"] / f"layer_{cell['layer']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, required=True)
    ap.add_argument("--stage", choices=["rows", "smoke", "full"], required=True)
    args = ap.parse_args()
    cells = job_cells(args.job)
    c0 = cells[0]
    model_tag, pert, cid = c0["model_tag"], c0["perturbation"], c0["condition_id"]
    smoke = args.stage != "full"
    log("job_start", job=args.job, stage=args.stage, cells=[c["cell"] for c in cells],
        model_tag=model_tag, perturbation=pert, condition_id=cid)

    import ov_common as ov
    qz = loader_quantizer(pert)
    causal, pipe = ov.load_quant_modules(qz)          # before any other cfv1_* import (module cache)
    qreg = ov.get_quant_registry(qz)
    target = next(x for x in qreg["causal_targets"] if x["condition_id"] == cid)  # used only to pick model/condition
    if target["model_tag"] != model_tag:
        raise RuntimeError("registry model drift")
    model_entry = next(x for x in qreg["models"] if x["model_tag"] == model_tag)
    tok = load_tokenizer(model_entry)

    built, todo = {}, []
    for c in cells:
        out = cell_out(c, args.stage)
        sj = out / "summary.json"
        if args.stage != "rows" and sj.is_file():
            st = json.loads(sj.read_text())
            if st.get("status") == "PASS" or "not_applicable" in st:
                log("cell_skip_existing", cell=c["cell"])
                continue
        exp, arm, protocol = c["experiment"], c["arm"], c["protocol"]
        if exp in ("E2", "GATE"):
            rs = build_e2_rows(tok, model_entry, model_tag, arm, smoke, protocol, pipe)
        elif exp == "E1":
            rs = build_e1_rows(tok, arm, smoke, protocol)
        elif exp == "O":
            rs = build_o_rows(tok, model_tag, smoke, protocol)
        else:
            raise RuntimeError(exp)
        if "not_applicable" in rs:
            log("not_applicable", cell=c["cell"], reason=rs["not_applicable"])
            if args.stage != "rows":
                save_json(out / "summary.json", {**c, "stage": args.stage, "not_applicable": rs["not_applicable"]})
            continue
        rows = rs["rows"]
        log("rows_built", cell=c["cell"], experiment=exp, arm=arm, protocol=protocol, n=len(rows),
            folds={f: sum(r["fold"] == f for r in rows) for f in range(5)}, stats=rs["stats"],
            mean_len=round(float(np.mean([len(r["tokens"]) for r in rows])), 1),
            max_len=int(max(len(r["tokens"]) for r in rows)))
        if args.stage == "rows":
            for r in rows[:1]:
                log("row_example", cell=c["cell"], row_id=r["row_id"], cand_ids=r.get("cand_ids"),
                    target=r.get("target"), head=repr(tok.decode(r["tokens"][:4])),
                    tail=repr(tok.decode(r["tokens"][-40:])))
            continue
        built[c["cell"]] = rs
        todo.append(c)
    if args.stage == "rows":
        print(f"RS17_ROWS_STAGE_PASS=true job={args.job}", flush=True)
        return
    if not todo:
        print(f"RS17_{args.stage.upper()}_PASS=true job={args.job} (nothing to do)", flush=True)
        return

    qckpt = redirect_quantized_checkpoint(qreg, cid)
    log("quantized_checkpoint", perturbation=pert, **qckpt)
    fp_model, q_model, noise_info = load_models(pert, qreg, target, causal, pipe, model_tag)
    if noise_info:
        log("noise_model", **noise_info)
    log("models_loaded", gpu=torch.cuda.get_device_name(0))
    failed = []
    for c in todo:
        t0 = time.time()
        try:
            run_cell(c, built[c["cell"]], args.stage, fp_model, q_model, pipe, tok, qckpt, noise_info,
                     cell_out(c, args.stage))
            log("cell_done", cell=c["cell"], seconds=round(time.time() - t0))
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(c["cell"])
            log("cell_failed", cell=c["cell"], error=f"{type(e).__name__}: {str(e)[:500]}")
        built.pop(c["cell"], None)
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"RS17 job {args.job}: failed cells {failed}")
    print(f"RS17_{args.stage.upper()}_PASS=true job={args.job}", flush=True)


if __name__ == "__main__":
    main()
