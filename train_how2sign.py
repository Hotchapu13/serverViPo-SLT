"""B1, paired numerical correction. No test decoding while selecting a model."""
import argparse
import fcntl
import json
import math
from importlib.metadata import version
import random
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from how2sign_run import (build, collate, digest, identity, inputs, load_data,
                         microbatch, restore, save, step, write_json)
from utils.evaluate import evaluate_results


def emit(out, event, **values):
    payload = dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values)
    line = json.dumps(payload, allow_nan=False)
    with (out / "events.jsonl").open("a") as f:
        print(line, file=f)
    write_json(out / "status.json", payload)
    print(line, flush=True)


def repetitive(sentence):
    words = sentence.split()
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    return max(grams.values(), default=0) >= 3


def select_probe(rows):
    # A fixed dev subset with approximately matched visual sequence lengths.
    ids = random.Random(42).sample(range(len(rows)), 96)
    return sorted(ids, key=lambda i: rows[i]["combined"])


@torch.no_grad()
def probe(model, ds, ids, out, tag, generate):
    model.eval()
    records = []
    for pos in range(0, len(ids), 4):
        indexes = ids[pos:pos+4]
        sp, _, mo, sl, _, ml, gloss, text, _ = inputs(collate(ds, indexes))
        v, lengths, _ = model._prepare_visual_input(sp, None, mo, sl, None, ml, gloss)
        j, _, mask = model._prepare_joint_input(v, lengths, [model.prompt]*len(indexes))
        labels = model.tokenizer(list(text), padding=True, return_tensors="pt").to("cuda")
        target = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
        ce = []
        for shift in (0, 2):
            logits = model.llm(inputs_embeds=j.roll(shift, 0), attention_mask=mask.roll(shift, 0),
                decoder_attention_mask=labels.attention_mask, labels=target,
                output_hidden_states=False, use_cache=False).logits
            nll = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), target, reduction="none")
            if not torch.isfinite(nll).all():
                raise FloatingPointError("Non-finite development loss")
            ce.append(nll.sum(1).tolist())
            del logits
        pred = [None]*4
        if generate and pos % 16 == 0:
            output = model.llm.generate(inputs_embeds=j, attention_mask=mask, num_beams=1,
                                        max_length=64, do_sample=False, use_cache=True)
            pred = model.tokenizer.batch_decode(getattr(output, "sequences", output), skip_special_tokens=True)
        for k, idx in enumerate(indexes):
            records.append(dict(id=ds.files[idx], swapped=ds.files[indexes[k-2]],
                                reference=text[k], prediction=pred[k], matched=ce[0][k],
                                wrong=ce[1][k], tokens=int(labels.attention_mask[k].sum())))
    write_json(out / f"probe-{tag}.json", records)
    tokens = sum(r["tokens"] for r in records)
    a, b = [sum(r[key] for r in records)/tokens for key in ("matched", "wrong")]
    predictions = [r["prediction"].lower() for r in records if r["prediction"] is not None]
    result = dict(dev_ce=a, swapped_ce=b, gain=b-a, examples=len(records), generated=len(predictions))
    if predictions:
        result.update(repeat_rate=sum(map(repetitive, predictions))/len(predictions),
                      unique=len(set(predictions)), empty=sum(not x.strip() for x in predictions))
    model.train()
    return result


@torch.no_grad()
def validate(model, ds, out, joint):
    model.eval()
    rows = []
    for i in range(0, len(ds), 2):
        ids = list(range(i, min(i + 2, len(ds))))
        batch = collate(ds, ids)
        pred, refs = model(*inputs(batch))
        for k, idx in enumerate(ids):
            rows.append(dict(id=ds.files[idx], reference=batch[4][k], scored_reference=refs[k],
                             prediction=pred[k]))
        if i % 100 == 0:
            emit(out, "validating", joint=joint, decoded=len(rows), total=len(ds))
    predictions = [x["prediction"] for x in rows]
    scores = evaluate_results(predictions, [x["scored_reference"] for x in rows])
    scores["repeat_rate"] = sum(map(repetitive, predictions)) / len(rows)
    write_json(out / f"dev-{joint:03d}.json", dict(scores=scores, rows=rows))
    return scores


def review_reason(history, joint, best, previous_best):
    if len(history) >= 3:
        recent = history[-3:]
        if all(p["empty"] >= 20 or p["unique"] <= 2 for p in recent):
            return "Three consecutive near-empty or nearly identical generation probes"
        if all(p["repeat_rate"] >= .8 and p["gain"] <= 0 for p in recent):
            return "Three consecutive highly repetitive probes without a visual gain"
        if joint >= 3 and all(p["gain"] <= 0 for p in recent):
            return "No visual gain on the latest three probes"
        if joint >= 3 and best < previous_best:
            return "Below the best December dev BLEU-4 at the same epoch"
    return None


def pause(out, reason, state):
    emit(out, "review", reason=reason, updates=state["updates"],
         completed_epochs=state["epoch"], best_bleu4=state["best"])
    with (out / "iterations.md").open("a") as f:
        print(f"\n**Paused at update {state['updates']}** — {reason}. "
              "Inspect the matched and swapped losses and saved generations before resuming.\n", file=f)


def data_batches(ds, order, cfg, offset, epoch):
    # Explicit order makes resuming at an optimizer boundary independent of worker prefetch.
    batches = [order[i:i+cfg["batch_size"]] for i in range(offset, len(order), cfg["batch_size"])]
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=ds.collate_fn,
                        generator=torch.Generator().manual_seed(cfg["seed"]+epoch),
                        num_workers=cfg["workers"],
                        **({"multiprocessing_context": "spawn", "prefetch_factor": 2} if cfg["workers"] else {}))
    return loader


def train(data, out, cfg, gate, resume):
    datasets, rows = load_data(data)
    ds, dev = datasets["train"], datasets["dev"]
    run = identity(cfg)
    proof = json.loads((gate / "passed.json").read_text())
    if proof["identity"] != run or proof["nonfinite"] or not proof["replay"] or proof["short"] != 105:
        raise ValueError("C1 evidence missing or incompatible")
    run["trainer"] = digest(Path(__file__))
    run["versions"] = {p: version(p)
                       for p in ("transformers", "peft", "numpy", "sacrebleu", "rouge-score")}
    run["base_revision"] = Path("data/models/models--bigscience--mt0-large/refs/main").read_text().strip()
    run["git"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    import sacrebleu
    run["scoring"] = dict(lowercase=True, tokenizer="13a", beams=5, max_length=128,
                          sacrebleu=sacrebleu.__version__, rouge="stemmed F1")
    if resume:
        original = json.loads((out / "config.json").read_text())
        # Non-code commits may follow launch. All runtime file hashes still have to match.
        run["git"] = original["git"]
        if run != original:
            raise ValueError("Configuration, code, inventory or hardware changed")
    else:
        write_json(out / "config.json", run)
    if not resume and shutil.disk_usage(out).free < 54 * 1024**3:
        raise RuntimeError("Insufficient space for checkpoints and 50 GiB reserve")
    model, optimizer, scheduler = build(cfg)
    latest = out / "last.pt"
    state = dict(identity=run, updates=0, epoch=0, offset=0, best=-1., stale=0, history=[],
                 sums={}, batches=0)
    if resume:
        state = restore(latest, model, optimizer, scheduler, run)
    ids = select_probe(rows["dev"])
    bs, acc = cfg["batch_size"], cfg["accumulate"]
    n = len(ds) // bs * bs
    per_epoch = math.ceil((n // bs) / acc)
    if not resume:
        save(latest, model, optimizer, scheduler, state)
    emit(out, "resume" if resume else "start", epoch=state["epoch"]+1, offset=state["offset"],
         updates=state["updates"], per_epoch=per_epoch, samples=len(ds))
    while state["epoch"] < cfg["warmup"] + cfg["epochs"]:
        epoch = state["epoch"]
        joint = epoch + 1 - cfg["warmup"]
        warmup = joint <= 0
        if warmup:
            model.freeze_all_parameters()
        elif joint == 1 or resume:
            model.unfreeze_lora_parameters()
        model.train()
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg["sampler_seed"]+epoch)).tolist()[:n]
        loader = data_batches(ds, order, cfg, state["offset"], epoch)
        t = time.monotonic()
        recent, batches, max_norm = Counter(), 0, 0.
        for b, batch in enumerate(loader):
            if b % acc == 0:
                group = min(acc, len(loader)-b)
                first = state["offset"]
            try:
                values = microbatch(model, batch, group, warmup)
                recent.update(values)
                batches += 1
                state["batches"] += 1
                for name, value in values.items():
                    state["sums"][name] = state["sums"].get(name, 0.) + value
                if b % acc + 1 != group:
                    continue
                norm = step(model, optimizer)
            except Exception as exc:
                emit(out, "invalid_update", error=str(exc), epoch=epoch+1, batch=b,
                     ids=[ds.files[i] for i in order[first:first+bs*group]])
                raise
            state["offset"] += bs*group
            state["updates"] += 1
            u = state["updates"]
            max_norm = max(max_norm, norm)
            end = state["offset"] == n
            position = dict(epoch=epoch+1, phase="warmup" if warmup else "joint", joint=max(joint, 0),
                            updates=u, epoch_updates=math.ceil(state["offset"]/(bs*acc)), per_epoch=per_epoch)
            if u in (1, 6) or u % cfg["log_every"] == 0 or end:
                elapsed = time.monotonic()-t
                emit(out, "training", **position, **{k: v/batches for k,v in recent.items()},
                     grad_max=max_norm, samples_per_sec=batches*bs/elapsed, lr=optimizer.param_groups[0]["lr"],
                     peak_gib=torch.cuda.max_memory_allocated()/2**30, skipped=0)
                recent.clear()
                batches, max_norm, t = 0, 0., time.monotonic()
            if (out / "PAUSE").exists() or shutil.disk_usage(out).free < 54 * 1024**3:
                save(latest, model, optimizer, scheduler, state)
                return pause(out, "Manual pause or disk reserve", state)
            if u % cfg["probe_every"] == 0 or end or u == 6:
                save(latest, model, optimizer, scheduler, state)
                metrics = probe(model, dev, ids, out, str(u), not warmup)
                emit(out, "probe", **position, **metrics)
                t = time.monotonic()
                if not warmup:
                    state["history"].append(metrics)
                    save(latest, model, optimizer, scheduler, state)
                    reason = review_reason(state["history"], 0, 0, 0)
                    if reason:
                        return pause(out, reason, state)
        means = {k: v / state["batches"] for k, v in state["sums"].items()}
        scores, reason = {}, None
        if not warmup and joint % cfg["validation_interval"] == 0:
            scores = validate(model, dev, out, joint)
            b4 = scores["BLEU-4"]
            if b4 > state["best"]:
                state["best"], state["stale"] = b4, 0
                tmp = out / "best.tmp"
                torch.save(model.state_dict(), tmp)
                tmp.replace(out / "best_model.pt")
                write_json(out / "best.json", dict(epoch=epoch+1, joint=joint, scores=scores))
            elif joint > 11:
                state["stale"] += 1
            scheduler.step(b4)
            # Compare only at predeclared full-dev milestones, never on test.
            goal = {3: .4986, 5: .7171, 9: .8496, 25: .8599}.get(joint, 0)
            reason = review_reason(state["history"], joint, state["best"], goal)
        emit(out, "epoch", epoch=epoch+1, joint=max(joint,0), updates=state["updates"],
             train=means, dev=scores, best=state["best"], lr=optimizer.param_groups[0]["lr"])
        with (out / "iterations.md").open("a") as f:
            next_action = reason or ("Continue paired comparison" if state["stale"] < cfg["patience"] else "Stop and compare")
            print(f"\n### Epoch {epoch+1} ({'warmup' if warmup else 'joint ' + str(joint)})\n"
                  f"\nTrain means {means}\n\nFull dev {scores or 'not scheduled'}\n"
                  f"\nLatest joint probe {state['history'][-1:] or 'pending'}\n\n{next_action}.", file=f)
        state.update(epoch=epoch+1, offset=0, sums={}, batches=0)
        save(latest, model, optimizer, scheduler, state)
        if state["stale"] >= cfg["patience"]:
            break
        if reason:
            return pause(out, reason, state)
    emit(out, "finished", best_bleu4=state["best"], epochs=state["epoch"], test="held out")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("../data"))
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/h2s_corrected.json"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = args.output
    if args.resume:
        if not (out / "last.pt").exists() or (out / "PAUSE").exists():
            p.error("Missing last.pt or PAUSE is still present")
        if json.loads((out / "status.json").read_text())["event"] == "finished":
            p.error("Run already complete")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            train(args.data, out, json.loads(args.config.read_text()), args.gate, args.resume)
        except Exception as exc:
            emit(out, "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
