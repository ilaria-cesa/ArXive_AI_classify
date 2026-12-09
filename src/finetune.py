"""Fine-tuning of a pretrained transformer encoder (SciBERT, ModernBERT) on the 7 technique classes.

Used by notebook 06. The whole network is trained (not only a classifier on top, as in notebook 05).

Design, in short
* Input: the pair (title, abstract), tokenized as a sentence pair and cut at `max_length` tokens (the longest of the
  two is shortened first, i.e. the abstract). The texts are cleaned with `preprocessing.clean_light`.
* Batches are built from papers of similar length (padding is wasted work); the order is random but fixed by the
  seed, so a run that is stopped can continue exactly where it was.
* fp16 mixed precision + loss scaling (T4), AdamW, linear warm-up then linear decay, gradient clipping, optional
  class weights in the loss. A batch that does not fit in the GPU is split in smaller pieces automatically.
* Everything needed to continue is saved every `ckpt_every_min` minutes in `ckpt_last.pt` (model, optimizer,
  scheduler, scaler, position in the epoch). At the end of each epoch the validation year is scored, the weights
  are saved in fp16 (`epoch{n}.pt`) and the validation logits (`val_logits_epoch{n}.npy`).
* Only the validation set is used here. The test year is never touched (notebook 07 loads the chosen weights).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

import preprocessing as pp

MODELS = {
    # name: (Hugging Face id, learning rate, notes)
    "scibert": {"hf": "allenai/scibert_scivocab_uncased", "lr": 2e-5},
    "modernbert": {"hf": "answerdotai/ModernBERT-base", "lr": 5e-5},
}


# ------------------------------------------------------------------ tokenization
def tokenize(df, tokenizer, max_length=384, chunk=20000):
    """Token ids of title + abstract as a sentence pair. Returns (list of int32 arrays, list of token_type arrays or None)."""
    titles = [pp.clean_light(t) for t in df["title"]]
    abstracts = [pp.clean_light(a) for a in df["abstract"]]
    ids, types = [], []
    for i in range(0, len(titles), chunk):
        enc = tokenizer(titles[i:i + chunk], abstracts[i:i + chunk], truncation="longest_first",
                        max_length=max_length, padding=False)
        ids += [np.asarray(x, dtype=np.int32) for x in enc["input_ids"]]
        if "token_type_ids" in enc:
            types += [np.asarray(x, dtype=np.int8) for x in enc["token_type_ids"]]
    return ids, (types or None)


def class_weights(y, K, mode):
    """None | 'balanced' | 'sqrt' (square root of the balanced weights) -> float32 array of K weights, or None."""
    if mode in (None, "none"):
        return None
    balanced = len(y) / (K * np.maximum(np.bincount(y, minlength=K), 1))
    w = balanced if mode == "balanced" else np.sqrt(balanced)
    return (w / w[y].mean()).astype(np.float32)          # average weight of a training paper = 1 (keeps the learning rate meaning)


# ------------------------------------------------------------------ batches
def make_batches(lengths, batch_size, seed, epoch, group=50):
    """Random batches of papers of similar length: shuffle, cut in groups of `group` batches, sort each group by length."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    perm = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(perm), batch_size * group):
        g = perm[i:i + batch_size * group]
        g = g[np.argsort(lengths[g], kind="stable")]
        out += [g[j:j + batch_size] for j in range(0, len(g), batch_size)]
    order = rng.permutation(len(out))
    return [out[k] for k in order]


def collate(idx, ids, types, pad_id, device):
    import torch
    L = max(len(ids[i]) for i in idx)
    x = np.full((len(idx), L), pad_id, dtype=np.int64)
    m = np.zeros((len(idx), L), dtype=np.int64)
    t = np.zeros((len(idx), L), dtype=np.int64) if types is not None else None
    for r, i in enumerate(idx):
        n = len(ids[i])
        x[r, :n], m[r, :n] = ids[i], 1
        if t is not None:
            t[r, :n] = types[i]
    b = {"input_ids": torch.from_numpy(x).to(device), "attention_mask": torch.from_numpy(m).to(device)}
    if t is not None:
        b["token_type_ids"] = torch.from_numpy(t).to(device)
    return b


# ------------------------------------------------------------------ model
def load_model(hf_id, num_labels, classes=None):
    from transformers import AutoConfig, AutoModelForSequenceClassification
    cfg = AutoConfig.from_pretrained(hf_id, num_labels=num_labels)
    if classes is not None:
        cfg.id2label, cfg.label2id = dict(enumerate(classes)), {c: i for i, c in enumerate(classes)}
    kw = {}
    if "modernbert" in hf_id.lower():
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False                                   # no torch.compile surprises with variable lengths
        kw["attn_implementation"] = "sdpa"                                  # no flash-attn on a T4
    return AutoModelForSequenceClassification.from_pretrained(hf_id, config=cfg, **kw)


def predict_logits(model, ids, types, pad_id, device, batch_size=128, use_amp=True):
    """Logits (float32, n x K) of every paper, in the original order. Sorted by length; the batch is halved if the GPU is full."""
    import torch
    model.eval()
    order = np.argsort([len(x) for x in ids], kind="stable")
    out, i = None, 0
    while i < len(order):
        idx = order[i:i + batch_size]
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(**collate(idx, ids, types, pad_id, device)).logits.float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size //= 2
            continue
        if out is None:
            out = np.zeros((len(ids), lg.shape[1]), dtype=np.float32)
        out[idx] = lg
        i += len(idx)
    return out


def _macro_f1(y, p, K):
    f1 = []
    for k in range(K):
        tp = np.sum((y == k) & (p == k)); fp = np.sum((y != k) & (p == k)); fn = np.sum((y == k) & (p != k))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * float(np.mean(f1))


def _atomic_save(obj, path):
    import torch
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------ the training loop
def fine_tune(run_dir, hf_id, tok_tr, y_tr, tok_va, y_va, classes, pad_id, *, epochs=3, lr=2e-5, batch_size=32,
              micro_batch=32, warmup=0.06, weight_decay=0.01, clip=1.0, weight_mode=None, seed=42,
              ckpt_every_min=20, max_steps=None, log_every=200, keep_state=False, verbose=True):
    """Train (or continue) one run. `tok_tr`/`tok_va` = (ids, types) from `tokenize`. Returns the summary dict of the run.

    Files in run_dir: config.json, state.json (history), ckpt_last.pt (removed at the end unless keep_state),
    epoch{n}.pt (fp16 weights), val_logits_epoch{n}.npy.
    `tok_va=None` (and `y_va=None`): no validation at all, for the final model trained on train + validation; the
    weights of every epoch are saved and the last one is the final model.
    `max_steps` is for tests only (stops after that many optimizer steps in total and does not mark the run finished).
    """
    import torch
    os.makedirs(run_dir, exist_ok=True)
    K = len(classes)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    ids_tr, types_tr = tok_tr
    ids_va, types_va = tok_va if tok_va is not None else (None, None)      # tok_va=None: final model, no validation (see below)
    y_tr = np.asarray(y_tr)
    y_va = None if y_va is None else np.asarray(y_va)
    len_tr = np.array([len(x) for x in ids_tr])
    steps_per_epoch = math.ceil(len(ids_tr) / batch_size)
    total_steps = epochs * steps_per_epoch

    cfg = dict(hf_id=hf_id, epochs=epochs, lr=lr, batch_size=batch_size, warmup=warmup, weight_decay=weight_decay, clip=clip,
               weight_mode=weight_mode, seed=seed, n_train=len(ids_tr), n_val=0 if ids_va is None else len(ids_va), steps_per_epoch=steps_per_epoch,
               max_len_seen=int(len_tr.max()), classes=list(classes))
    cfg_file, state_file, ckpt_file = f"{run_dir}/config.json", f"{run_dir}/state.json", f"{run_dir}/ckpt_last.pt"
    if os.path.exists(cfg_file):
        old = json.load(open(cfg_file))
        diff = {k: (old[k], cfg[k]) for k in cfg if k != "max_len_seen" and old.get(k) != cfg[k]}
        if diff:
            raise RuntimeError(f"{run_dir} was started with other settings {diff}. Use another folder or delete this one.")
    _atomic_json(cfg, cfg_file)
    state = json.load(open(state_file)) if os.path.exists(state_file) else {"history": [], "fit_s": 0.0, "finished": False}
    if state["finished"]:
        if verbose:
            print("run already finished:", run_dir)
        return state

    torch.manual_seed(seed)
    model = load_model(hf_id, K, classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    no_decay = lambda n: n.endswith(".bias") or "norm" in n.lower() or "LayerNorm" in n
    groups = [{"params": [p for n, p in model.named_parameters() if not no_decay(n)], "weight_decay": weight_decay},
              {"params": [p for n, p in model.named_parameters() if no_decay(n)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr, fused=use_amp)
    warm = max(1, int(warmup * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cw = class_weights(y_tr, K, weight_mode)
    loss_fn = torch.nn.CrossEntropyLoss(weight=None if cw is None else torch.tensor(cw, device=device), reduction="sum")

    epoch, step_in_epoch = 0, 0
    if os.path.exists(ckpt_file):
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch, step_in_epoch, micro_batch = ck["epoch"], ck["step_in_epoch"], ck.get("micro_batch", micro_batch)
        if verbose:
            print(f"continuing from epoch {epoch + 1}, step {step_in_epoch}/{steps_per_epoch} "
                  f"(trained so far: {state['fit_s'] / 60:.0f} min)")
        del ck
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_ckpt():
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch, "step_in_epoch": step_in_epoch, "micro_batch": micro_batch}, ckpt_file)
        _atomic_json(state, state_file)

    steps_done = epoch * steps_per_epoch + step_in_epoch
    t_session, t_ckpt = time.time(), time.time()
    fit_before = state["fit_s"]
    run_loss, run_n, t_log = 0.0, 0, time.time()
    stopped_early = False

    while epoch < epochs:
        logits_file = f"{run_dir}/val_logits_epoch{epoch + 1}.npy"
        if step_in_epoch < steps_per_epoch:
            batches = make_batches(len_tr, batch_size, seed, epoch)
            model.train()
            for b in range(step_in_epoch, steps_per_epoch):
                idx = batches[b]
                while True:                                           # retry with a smaller micro-batch if the GPU is full
                    try:
                        opt.zero_grad(set_to_none=True)
                        tot = 0.0
                        for j in range(0, len(idx), micro_batch):
                            sub = idx[j:j + micro_batch]
                            batch = collate(sub, ids_tr, types_tr, pad_id, device)
                            yb = torch.from_numpy(y_tr[sub].astype(np.int64)).to(device)
                            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                                lg = model(**batch).logits
                            loss = loss_fn(lg.float(), yb) / len(idx)         # sum over the micro-batch / size of the whole batch
                            scaler.scale(loss).backward()
                            tot += float(loss.detach())
                        break
                    except torch.cuda.OutOfMemoryError:
                        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                        if micro_batch == 1:
                            raise
                        micro_batch = max(1, micro_batch // 2)
                        if verbose:
                            print("GPU full: micro-batch reduced to", micro_batch)
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(opt); scaler.update(); sched.step()
                step_in_epoch += 1; steps_done += 1
                run_loss += tot; run_n += 1
                state["fit_s"] = fit_before + (time.time() - t_session)
                if verbose and steps_done % log_every == 0:
                    dt = time.time() - t_log
                    print(f"epoch {epoch + 1}/{epochs} step {step_in_epoch}/{steps_per_epoch} | loss {run_loss / run_n:.4f} | "
                          f"{log_every * batch_size / dt:.0f} papers/s | lr {sched.get_last_lr()[0]:.2e} | "
                          f"{state['fit_s'] / 60:.0f} min trained", flush=True)
                    run_loss, run_n, t_log = 0.0, 0, time.time()
                if max_steps is not None and steps_done >= max_steps:
                    stopped_early = True
                    break
                if time.time() - t_ckpt > ckpt_every_min * 60 and step_in_epoch < steps_per_epoch:
                    save_ckpt(); t_ckpt = time.time()
            if stopped_early:
                save_ckpt()
                break
            save_ckpt(); t_ckpt = time.time()                          # epoch trained, validation still to do

        if ids_va is None:                                             # final model: only the weights of this epoch are saved
            if not os.path.exists(f"{run_dir}/epoch{epoch + 1}.pt"):
                _atomic_save({"state_dict": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                              "classes": list(classes), "hf_id": hf_id, "epoch": epoch + 1}, f"{run_dir}/epoch{epoch + 1}.pt")
                state["history"] = [h for h in state["history"] if h["epoch"] != epoch + 1] + [
                    {"epoch": epoch + 1, "fit_s_at_end": round(state["fit_s"], 1)}]
                if verbose:
                    print(f"=== epoch {epoch + 1} done, weights saved | {state['fit_s'] / 60:.0f} min trained", flush=True)
        elif not os.path.exists(logits_file):                          # validation + weights of this epoch
            t0 = time.time()
            lg = predict_logits(model, ids_va, types_va, pad_id, device, use_amp=use_amp)
            pred_s = time.time() - t0
            f1 = _macro_f1(y_va, lg.argmax(1), K)
            acc = 100 * float(np.mean(lg.argmax(1) == y_va))
            _atomic_save({"state_dict": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                          "classes": list(classes), "hf_id": hf_id, "epoch": epoch + 1}, f"{run_dir}/epoch{epoch + 1}.pt")
            np.save(f"{run_dir}/val_logits_epoch{epoch + 1}.npy", lg.astype(np.float16))
            state["history"] = [h for h in state["history"] if h["epoch"] != epoch + 1] + [
                {"epoch": epoch + 1, "val_macro_f1": round(f1, 2), "val_accuracy": round(acc, 2), "predict_s": round(pred_s, 1),
                 "fit_s_at_end": round(state["fit_s"], 1)}]
            if verbose:
                print(f"=== epoch {epoch + 1}: validation macro-F1 {f1:.2f} | accuracy {acc:.2f} | scoring {pred_s:.0f} s", flush=True)
        epoch += 1; step_in_epoch = 0
        save_ckpt(); t_ckpt = time.time()

    state["n_params"] = n_params
    state["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None
    state["micro_batch"] = micro_batch
    if not stopped_early:
        state["finished"] = True
        if not keep_state and os.path.exists(ckpt_file):
            os.remove(ckpt_file)
    _atomic_json(state, state_file)
    return state


def best_epoch(run_dir):
    """(epoch, val logits of that epoch, state dict) — the epoch with the best validation macro-F1."""
    state = json.load(open(f"{run_dir}/state.json"))
    best = max(state["history"], key=lambda h: h["val_macro_f1"])
    lg = np.load(f"{run_dir}/val_logits_epoch{best['epoch']}.npy").astype(np.float32)
    return best["epoch"], lg, state


def load_trained(run_dir, epoch, device=None):
    """Model with the weights saved at the end of `epoch` (used by the check of notebook 06 and by notebook 07)."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(f"{run_dir}/epoch{epoch}.pt", map_location="cpu", weights_only=False)
    model = load_model(ck["hf_id"], len(ck["classes"]), ck["classes"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    return model.to(device).eval()
