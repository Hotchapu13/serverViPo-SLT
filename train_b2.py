"""B2. Select on dev only. Stop after five joint epochs for a human decision."""
import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import random
import shutil
import subprocess
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader

from b2_model import build, plan, signature
from how2sign_run import (collate, digest, inputs, load_data, microbatch, restore,
                         save, step, write_json)
from train_how2sign import emit, probe, repetitive, select_probe, validate


def four_way(video, text, order):
    v = video[order].reshape(-1, 4, video.size(-1))
    t = text[order].reshape_as(v)
    scores = v @ t.transpose(1, 2)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Invalid validation embeddings")
    target = torch.arange(4)
    return {key: (scores.argmax(axis) == target).float().mean().item()
            for key, axis in (("v2t", 2), ("t2v", 1))}


@torch.no_grad()
def alignment(model, dev, rows, out, tag):
    # Keep the candidate pool and grouping fixed across checkpoints.
    model.eval()
    pool = random.Random(42).sample(range(len(dev)), 512)
    pool.sort(key=lambda i: rows[i]["combined"])
    videos, texts = [], []
    for pos in range(0, len(pool), 4):
        batch = inputs(collate(dev, pool[pos:pos+4]))
        v, lengths, _ = model._prepare_visual_input(*batch[:7])
        _, visual, _ = model._prepare_joint_input(v, lengths, [model.prompt]*4)
        img, txt = model.prep_cont_tensors(visual, batch[-1])
        videos.append(img.cpu())
        texts.append(txt.cpu())
    video, text = torch.cat(videos), torch.cat(texts)
    ordered = list(range(len(pool)))
    similar = four_way(video, text, ordered)
    random.Random(43).shuffle(ordered)
    mixed = four_way(video, text, ordered)
    result = dict(similar=similar, mixed=mixed, alignment=sum(similar.values())/2)
    write_json(out/f"retrieval-{tag}.json", dict(ids=[dev.files[i] for i in pool],
                                               shuffled_positions=ordered, **result))
    model.train()
    return result


@torch.no_grad()
def beam_check(model, dev, ids, out, joint):
    # Fixed 24-example subset across the length spectrum, same beam settings as full dev.
    model.eval()
    examples = []
    subset = ids[::4]
    for pos in range(0, len(subset), 2):
        indexes = subset[pos:pos+2]
        pred, refs = model(*inputs(collate(dev, indexes)))
        examples.extend(dict(id=dev.files[i], reference=r, prediction=p)
                        for i, r, p in zip(indexes, refs, pred))
    write_json(out/f"beam-{joint}.json", examples)
    predictions = [e["prediction"] for e in examples]
    model.train()
    return dict(repeat_rate=sum(map(repetitive, predictions))/len(predictions),
                empty=sum(not p.strip() for p in predictions), unique=len(set(predictions)))


def review(history, gains, joint, best, beam):
    if joint == 0:
        epoch = len(history)
        if epoch % 5:
            return None
        recent = sum(history[-3:])/3
        if recent <= .25 or (epoch >= 10 and recent < .30):
            return "Weak similar-length retrieval. Check timing, features and training loss."
        if epoch >= 10 and recent < max(history[:-3]) - .07:
            return "Retrieval fell over seven points. Review the strongest alignment checkpoint."
    else:
        if beam["empty"] >= 20 or beam["unique"] <= 2:
            return "Collapsed beam predictions. Inspect saved generations."
        if len(gains) >= 3 and max(gains[-3:]) <= 0 and (joint >= 3 or beam["repeat_rate"] >= .8):
            return "No recent matched-video benefit. Check beam output and alignment."
        if joint == 3 and best < .4986:
            return "Best dev BLEU-4 below 17b at joint epoch 3. Review before spending more GPU time."
    return None


def run_identity(cfg, gate):
    run = signature(cfg)
    proof = json.loads((gate/"passed.json").read_text())
    if proof["identity"] != run or not all(proof[k] for k in ("replay", "beam", "padding")):
        raise ValueError("C2 evidence missing or incompatible")
    for name in ("train_how2sign.py", "train_b2.py"):
        run["sources"][name] = digest(Path(name))
    run["versions"] = {p: version(p) for p in ("transformers", "peft", "numpy", "sacrebleu", "rouge-score")}
    run["scoring"] = dict(lowercase=True, tokenizer="13a", beams=5, max_length=128)
    return run


def record(out, summary):
    with (out/"iterations.md").open("a") as f:
        print("\n" + summary, file=f)


def train(out, gate, resume):
    cfg = json.loads(Path("configs/h2s_b2.json").read_text())
    run = run_identity(cfg, gate)
    latest = out/"last.pt"
    if shutil.disk_usage(out).free < 54 * 1024**3:
        raise RuntimeError("Insufficient disk reserve")
    datasets, rows = load_data(Path("../data"))
    ds, dev = datasets["train"], datasets["dev"]
    model, optimizer, scheduler = build(cfg)
    state = dict(identity=run, epoch=0, offset=0, updates=0, best=-1., best_alignment=-1.,
                 sums={}, samples=0, history=[], gains=[])
    if resume:
        state = restore(latest, model, optimizer, scheduler, run)
    else:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        write_json(out/"config.json", dict(git=git, **run))
        save(latest, model, optimizer, scheduler, state)

    def pause(reason):
        save(latest, model, optimizer, scheduler, state)
        record(out, f"**Review at update {state['updates']}** — {reason}")
        emit(out, "review", updates=state["updates"], completed_epochs=state["epoch"], reason=reason)

    ids = select_probe(rows["dev"])
    # The sampler is refilled only after exhaustion. Worker queues do not
    # determine the saved offset. The feature loader has no random transforms.
    sampler = []
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=ds.collate_fn,
                        generator=torch.Generator().manual_seed(cfg["seed"]),
                        num_workers=cfg["workers"], persistent_workers=True, pin_memory=True,
                        multiprocessing_context="spawn", prefetch_factor=2)
    emit(out, "resume" if resume else "start", updates=state["updates"],
         epoch=state["epoch"]+1, offset=state["offset"], samples=len(ds), workers=cfg["workers"])
    if not resume:
        emit(out, "initial_alignment", **alignment(model, dev, rows["dev"], out, "initial"))
    while state["epoch"] < cfg["warmup"] + cfg["epochs"]:
        epoch = state["epoch"]+1
        joint = max(0, epoch-cfg["warmup"])
        warm = joint == 0
        model.train()
        if warm:
            model.freeze_all_parameters()
        else:
            model.unfreeze_lora_parameters()
        groups = plan(rows["train"], cfg, epoch-1)
        sampler[:] = [b for group in groups[state["offset"]:] for b in group]
        stream = iter(loader)
        recent, samples, peak = Counter(), 0, 0.
        t = time.monotonic()
        for pos in range(state["offset"], len(groups)):
            group = groups[pos]
            n = sum(map(len, group))
            try:
                for indexes in group:
                    # Weight microbatch means by example count when splitting long inputs.
                    values = microbatch(model, next(stream), n/len(indexes), warm)
                    for key, val in values.items():
                        recent[key] += val * len(indexes)
                        state["sums"][key] = state["sums"].get(key, 0.) + val * len(indexes)
                peak = max(peak, step(model, optimizer))
            except Exception as exc:
                emit(out, "invalid_update", error=str(exc), epoch=epoch, offset=pos,
                     ids=[ds.files[i] for batch in group for i in batch])
                raise
            samples += n
            state["samples"] += n
            state["offset"] = pos+1
            state["updates"] += 1
            u = state["updates"]
            end = pos+1 == len(groups)
            position = dict(epoch=epoch, phase="warmup" if warm else "joint", joint=joint,
                            updates=u, epoch_updates=pos+1, per_epoch=len(groups))
            if u in (1, 6) or u % cfg["log_every"] == 0 or end:
                emit(out, "training", **position, **{k: v/samples for k, v in recent.items()},
                     grad_max=peak, samples_per_sec=samples/(time.monotonic()-t),
                     lr=optimizer.param_groups[0]["lr"], peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     skipped=0)
                recent, samples, peak, t = Counter(), 0, 0., time.monotonic()
            if (out/"PAUSE").exists() or shutil.disk_usage(out).free < 54*1024**3:
                return pause("Manual pause or disk reserve. Check free space before resuming.")
            if u == 6 or (u % cfg["probe_every"] == 0 and not end):
                save(latest, model, optimizer, scheduler, state)
                if not warm:
                    metrics = probe(model, dev, ids, out, str(u), False)
                    state["gains"].append(metrics["gain"])
                    emit(out, "probe", **position, **metrics)
                t = time.monotonic()
        if state["samples"] != len(ds):
            raise RuntimeError("Incomplete training epoch")
        save(latest, model, optimizer, scheduler, state)
        retrieval = alignment(model, dev, rows["dev"], out, epoch)
        scores, beam, metrics = {}, {}, {}
        better = False
        if warm:
            state["history"].append(retrieval["alignment"])
            if retrieval["alignment"] > state["best_alignment"]:
                state["best_alignment"] = retrieval["alignment"]
                better = True
        else:
            metrics = probe(model, dev, ids, out, f"epoch-{epoch}", False)
            state["gains"].append(metrics["gain"])
            beam = beam_check(model, dev, ids, out, joint)
            emit(out, "beam_probe", joint=joint, **beam, **metrics)
            if joint in (1, 3, 5):
                scores = validate(model, dev, out, joint)
                scheduler.step(scores["BLEU-4"])
                if scores["BLEU-4"] > state["best"]:
                    state["best"] = scores["BLEU-4"]
                    better = True
        reason = review(state["history"], state["gains"], joint, state["best"], beam)
        means = {k: v/state["samples"] for k, v in state["sums"].items()}
        state.update(epoch=epoch, offset=0, samples=0, sums={})
        if better:
            name = "best_alignment" if warm else "best_translation"
            save(out/f"{name}.pt", model, optimizer, scheduler, state)
            write_json(out/f"{name}.json", dict(epoch=epoch, joint=joint, scores=scores, **retrieval))
        save(latest, model, optimizer, scheduler, state)
        decision = reason or ("Review before any further training" if joint == cfg["epochs"]
                              else "Start joint training" if epoch == cfg["warmup"] else "Continue")
        result = dict(epoch=epoch, joint=joint, updates=state["updates"], train=means, **retrieval,
                      probe=metrics, beam=beam, dev=scores, best_bleu4=state["best"], decision=decision)
        emit(out, "epoch", **result)
        record(out, f"### Epoch {epoch} — {decision}\n\n" + json.dumps(result, allow_nan=False))
        if reason:
            return pause(reason)
    emit(out, "complete", updates=state["updates"], best_bleu4=state["best"],
         reason="Five joint epochs. Review before extending. Test remains sealed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.output
    if not args.resume:
        out.mkdir(exist_ok=False)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            train(out, args.gate, args.resume)
        except Exception as exc:
            emit(out, "failed", error=str(exc))
            record(out, f"**Failure** — {exc}. Inspect the service log and last valid checkpoint.")
            raise


if __name__ == "__main__":
    main()
