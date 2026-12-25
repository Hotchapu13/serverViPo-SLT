"""Continue B2 from a verified checkpoint, without another warmup."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import subprocess
import time

import torch
from torch.utils.data import DataLoader

from b2_compare import ARCHIVE_SHA, compare, pause_reason
from b2_model import build, plan
from how2sign_run import (collate, digest, load_data, microbatch, restore, save, step, write_json)
from train_b2 import alignment, beam_check, record, review, run_identity
from train_how2sign import emit, probe, select_probe

PARENT_SHA = "e08ecdb3f23c5f56a4f7885be78ce27d5145060d0b7ca205e460316bbc45a52e"
TARGET = 10
PARENT_DEV_CE = 2.7136140615754383  # B2 epoch 55, 96-example matched probe
FULL_DEV = (7, 10)
JOINT10_SHA = "2dd915256ec5883dfe4cff666d5ff6a6f110ae48e316efe8700372595fe48162"
JOINT10_TRAINER_SHA = "3f71e93ad7ee8c0c7f76e9710fb82ad1a5a2478b599620d2651bb5f3c67bb343"
REVIEW_INTERVAL = 3
PLATEAU_CHECKS = 3


def identities(root, from_ten=False):
    cfg = json.loads(Path("configs/h2s_b2.json").read_text())
    parent = run_identity(cfg, root/"C2-50-20261223")
    run = dict(parent, config=dict(cfg, epochs=TARGET),
               sources={**parent["sources"], **{p: digest(Path(p)) for p in
                                               ("continue_b2.py", "b2_compare.py")}},
               parent_checkpoint=PARENT_SHA, archived_control=ARCHIVE_SHA,
               full_dev=list(FULL_DEV), alternative=dict(no_repeat_ngram_size=4))
    if from_ten:
        # Only the continuation driver changed since the pinned epoch 10 run.
        # Check every other runtime hash and setting against the current environment.
        parent = dict(run, sources={**run["sources"], "continue_b2.py": JOINT10_TRAINER_SHA})
        run = dict(run, config=dict(cfg, epochs=None), parent_checkpoint=JOINT10_SHA,
                   full_dev=dict(first=12, interval=REVIEW_INTERVAL), plateau_checks=PLATEAU_CHECKS)
    return parent, run


def full_validation(joint, from_ten):
    if from_ten:
        return joint >= 12 and (joint - 12) % REVIEW_INTERVAL == 0
    return joint in FULL_DEV


def plateau_reason(state, result, ce):
    # Count a review as stale only if none of the three validation signals improves.
    current = [result["original"]["BLEU-4"], result["block4"]["BLEU-4"], -ce]
    best = state["review_best"]
    improved = any(x > y for x, y in zip(current, best))
    state["review_best"] = [max(x, y) for x, y in zip(current, best)]
    state["stale"] = 0 if improved else state["stale"] + 1
    if state["stale"] >= PLATEAU_CHECKS:
        return "Three full reviews without improvement in either BLEU-4 or matched dev CE."
    return None


def import_joint_ten(out, parent, run, model, optimizer, scheduler):
    previous = out.parent/"B2-next-20261224"
    source = previous/"best_translation.pt"
    if digest(source) != JOINT10_SHA:
        raise ValueError("Unexpected joint 10 checkpoint")
    state = restore(source, model, optimizer, scheduler, parent)
    if (state["epoch"], state["updates"], state["offset"], state["samples"], state["compared"]) != (
            60, 107880, 0, 0, True):
        raise ValueError("Expected a completed joint epoch 10")
    with (previous/"events.jsonl").open() as log:
        anchor = next(e for e in map(json.loads, log) if e["event"] == "epoch" and e["joint"] == 10)
    if anchor["updates"] != state["updates"] or anchor["dev"]["BLEU-4"] != state["best"]:
        raise ValueError("Joint 10 metrics and checkpoint disagree")
    state.update(identity=run, stale=0, review_best=[
        state["best"], anchor["block4"]["BLEU-4"], -anchor["probe"]["dev_ce"]])
    save(out/"last.pt", model, optimizer, scheduler, state)
    record(out, "### Joint 10 restored at update 107880. Continue from joint 11. "
           "Run both dev decoders every third joint epoch starting at 12.")
    return state


def require_parent(state):
    if (state["epoch"], state["updates"], state["offset"], state["samples"]) != (55, 98890, 0, 0):
        raise ValueError("Expected completed B2 joint epoch 5")


def checked_plan(rows, cfg, epoch):
    groups = plan(rows, cfg, epoch-1)
    if len(groups) != 1798 or sorted(i for g in groups for b in g for i in b) != list(range(len(rows))):
        raise ValueError("Unexpected update count or sample coverage")
    return groups


def milestone_reason(previous, current, previous_ce, ce):
    # Do not stop solely on a noisy BLEU change. Look for corroboration.
    if (all(current[k]["BLEU-4"] <= previous[k]["BLEU-4"] for k in ("original", "block4"))
            and ce >= previous_ce):
        return "Neither decoder improved at joint 7 and matched dev CE stalled or worsened. Review."
    return None


def one_update(model, optimizer, stream, group):
    n = sum(map(len, group))
    totals = Counter()
    for indexes in group:
        values = microbatch(model, next(stream), n/len(indexes), False)
        totals.update({k: v*len(indexes) for k, v in values.items()})
    return totals, n, step(model, optimizer)


def start_from_parent(out, parent, run, model, optimizer, scheduler, ds, rows):
    source = out.parent/"B2-20261223/best_translation.pt"
    if digest(source) != PARENT_SHA:
        raise ValueError("Unexpected B2 checkpoint")
    state = restore(source, model, optimizer, scheduler, parent)
    require_parent(state)
    # Confirm that the next actual accumulation group fits with restored optimizer
    # state. Discard this update and restore all buffers, weights and random states.
    model.train()
    model.unfreeze_lora_parameters()
    group = checked_plan(rows, run["config"], 56)[0]
    totals, n, norm = one_update(model, optimizer, (collate(ds, b) for b in group), group)
    state = restore(source, model, optimizer, scheduler, parent)
    state.update(identity=run, compared=False)
    save(out/"last.pt", model, optimizer, scheduler, state)
    emit(out, "restore_check", parent_updates=state["updates"], samples=n, grad_norm=norm,
         loss=totals["loss"]/n, retained_updates=0, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    return state


def train(out, resume, from_ten=False):
    parent, run = identities(out.parent, from_ten)
    cfg = run["config"]
    latest = out/"last.pt"
    if not resume:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        write_json(out/"config.json", dict(run, git=git))
    emit(out, "loading", resume=resume, target=cfg["epochs"])
    if pause_reason(out):
        raise InterruptedError(pause_reason(out))
    datasets, rows = load_data(Path("../data"))
    ds, dev = datasets["train"], datasets["dev"]
    model, optimizer, scheduler = build(cfg)
    if resume and latest.exists():
        state = restore(latest, model, optimizer, scheduler, run)
    elif from_ten:
        state = import_joint_ten(out, parent, run, model, optimizer, scheduler)
    else:
        state = start_from_parent(out, parent, run, model, optimizer, scheduler, ds, rows["train"])
    if not state["compared"]:
        require_parent(state)
        archived = out.parent/"B2-20261223/dev-005.json"
        result = compare(model, dev, out, 5, PARENT_SHA, archived)
        # Clear any eval-side random state changes before starting epoch 6.
        state = restore(latest, model, optimizer, scheduler, run)
        state.update(compared=True, baseline=result)
        save(latest, model, optimizer, scheduler, state)
        record(out, "### Epoch 5 paired validation\n\n" + json.dumps(result) +
               "\n\nProceed with unchanged training. Only the original beam selects checkpoints.")

    def pause(reason):
        record(out, f"**Review at update {state['updates']}** — {reason}")
        emit(out, "review", updates=state["updates"], completed_epochs=state["epoch"], reason=reason)

    sampler = []
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=ds.collate_fn,
                        generator=torch.Generator().manual_seed(cfg["seed"]),
                        num_workers=cfg["workers"], persistent_workers=True, pin_memory=True,
                        multiprocessing_context="spawn", prefetch_factor=2)
    ids = select_probe(rows["dev"])
    emit(out, "resume" if resume else "start", epoch=state["epoch"]+1,
         updates=state["updates"], offset=state["offset"], workers=cfg["workers"])
    model.unfreeze_lora_parameters()
    while from_ten or state["epoch"] < cfg["warmup"] + TARGET:
        if reason := pause_reason(out):
            return pause(reason)
        epoch = state["epoch"]+1
        joint = epoch-cfg["warmup"]
        groups = checked_plan(rows["train"], cfg, epoch)
        offset = state["offset"]
        if not 0 <= offset <= len(groups) or state["updates"] != (epoch-1)*len(groups)+offset:
            raise ValueError("Checkpoint position disagrees with epoch plan")
        model.train()
        sampler[:] = [b for g in groups[offset:] for b in g]
        stream = iter(loader) if sampler else None
        recent, samples, peak, t = Counter(), 0, 0., time.monotonic()
        for pos in range(offset, len(groups)):
            try:
                totals, n, norm = one_update(model, optimizer, stream, groups[pos])
            except Exception as exc:
                emit(out, "invalid_update", error=str(exc), epoch=epoch, offset=pos,
                     ids=[ds.files[i] for b in groups[pos] for i in b])
                raise
            samples += n
            recent.update(totals)
            peak = max(peak, norm)
            for k, v in totals.items():
                state["sums"][k] = state["sums"].get(k, 0.) + v
            state["samples"] += n
            state["offset"] = pos+1
            state["updates"] += 1
            u = state["updates"]
            end = pos+1 == len(groups)
            info = dict(epoch=epoch, joint=joint, phase="joint", epoch_updates=pos+1,
                        updates=u, per_epoch=len(groups))
            if pos == offset or u % cfg["log_every"] == 0 or end:
                emit(out, "training", **info, **{k: v/samples for k,v in recent.items()},
                     grad_max=peak, samples_per_sec=samples/(time.monotonic()-t),
                     lr=optimizer.param_groups[0]["lr"], peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     skipped=0)
                recent, samples, peak, t = Counter(), 0, 0., time.monotonic()
            if reason := pause_reason(out):
                save(latest, model, optimizer, scheduler, state)
                return pause(reason)
            if end or pos == offset or u % cfg["probe_every"] == 0:
                if not end and u % cfg["probe_every"] == 0:
                    check = probe(model, dev, ids, out, str(u), False)
                    state["gains"].append(check["gain"])
                    emit(out, "probe", **info, **check)
                save(latest, model, optimizer, scheduler, state)
                t = time.monotonic()
        if state["samples"] != len(ds):
            raise RuntimeError("Incomplete training epoch")

        retrieval = alignment(model, dev, rows["dev"], out, epoch)
        metrics = probe(model, dev, ids, out, f"epoch-{epoch}", False)
        state["gains"].append(metrics["gain"])
        beam = beam_check(model, dev, ids, out, joint)
        emit(out, "beam_probe", joint=joint, **beam, **metrics)
        reason = review(state["history"], state["gains"], joint, state["best"], beam)
        scores, alternative, better = {}, {}, False
        if full_validation(joint, from_ten):
            result = compare(model, dev, out, joint, digest(latest))
            scores, alternative = result["original"], result["block4"]
            if from_ten:
                reason = reason or plateau_reason(state, result, metrics["dev_ce"])
            elif joint == 7:
                reason = reason or milestone_reason(state["baseline"], result,
                                                     PARENT_DEV_CE, metrics["dev_ce"])
            scheduler.step(scores["BLEU-4"])
            if scores["BLEU-4"] > state["best"]:
                state["best"] = scores["BLEU-4"]
                better = True
        means = {k: v/state["samples"] for k, v in state["sums"].items()}
        state.update(epoch=epoch, offset=0, samples=0, sums={})
        if full_validation(joint, from_ten):
            save(out/f"joint-{joint:03d}.pt", model, optimizer, scheduler, state)
        if better:
            save(out/"best_translation.pt", model, optimizer, scheduler, state)
            write_json(out/"best_translation.json", dict(joint=joint, scores=scores))
        save(latest, model, optimizer, scheduler, state)
        decision = reason or ("Review before extending" if joint == TARGET else "Continue")
        summary = dict(epoch=epoch, joint=joint, updates=state["updates"], train=means, **retrieval,
                       probe=metrics, beam=beam, dev=scores, block4=alternative,
                       best_bleu4=state["best"], stale_checks=state.get("stale", 0), decision=decision)
        emit(out, "epoch", **summary)
        record(out, f"### Joint epoch {joint} — {decision}\n\n" + json.dumps(summary))
        if reason:
            return pause(reason)
    emit(out, "complete", updates=state["updates"], best_bleu4=state["best"],
         reason="Ten joint epochs completed. Review before extending. Test remains sealed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--from-ten", action="store_true", help="Continue joint 10 until plateau or safety pause")
    args = parser.parse_args()
    out = args.output
    if not args.resume:
        out.mkdir(exist_ok=False)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            train(out, args.resume, args.from_ten)
        except InterruptedError as exc:
            record(out, f"**Review** — {exc}")
            emit(out, "review", reason=str(exc))
        except Exception as exc:
            record(out, f"**Failure** — {exc}. Inspect the log before resuming.")
            emit(out, "failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
