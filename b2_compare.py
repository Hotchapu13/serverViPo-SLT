"""Paired dev-only decoding for B2. Preserve the original forward and batch order."""
import json
import math
import shutil
from pathlib import Path
from unittest.mock import patch

import torch

from how2sign_run import collate, digest, inputs, write_json
from train_how2sign import emit, repetitive
from utils.evaluate import evaluate_results

ARCHIVE_SHA = "9228c7b2a976b73982851c2a92af003e7d08e527b7280c325095e140f3454e17"


def pause_reason(out):
    if (out/"PAUSE").exists():
        return "Manual pause"
    if shutil.disk_usage(out).free < 54*1024**3:
        return "Disk reserve"
    return None


def score(rows):
    pred = [r["prediction"] for r in rows]
    refs = [r["scored_reference"] for r in rows]
    metrics = evaluate_results(pred, refs)
    metrics.update(repeat_rate=sum(map(repetitive, pred))/len(rows),
                   words=sum(len(s.split()) for s in pred),
                   reference_words=sum(len(s.split()) for s in refs),
                   unique=len(set(pred)), empty=sum(not s.strip() for s in pred),
                   missing_eos=sum(not r["eos"] for r in rows) if "eos" in rows[0] else None)
    return metrics


def check_rows(rows, ds, complete):
    if complete and len(rows) != len(ds):
        raise ValueError("Incomplete dev output")
    if not complete and len(rows) != len(ds) and len(rows) % 2:
        raise ValueError("Partial output breaks paired batch order")
    if len(rows) > len(ds) or any(r["id"] != ds.files[i] or r["reference"] != ds.text[ds.files[i]]
                                 for i, r in enumerate(rows)):
        raise ValueError("Dev IDs or references changed")


def archived_control(path, dev):
    if digest(path) != ARCHIVE_SHA:
        raise ValueError("Original B2 epoch 5 translations changed")
    data = json.loads(path.read_text())
    check_rows(data["rows"], dev, True)
    scores = score(data["rows"])
    for key, value in data["scores"].items():
        if not math.isclose(scores[key], value, abs_tol=1e-9):
            raise ValueError(f"Cannot reproduce archived {key}")
    return data["rows"], scores


@torch.no_grad()
def decode(model, dev, out, joint, decoder, checkpoint):
    """Only resume predictions for identical model weights, run and decode settings."""
    path = out/f"dev-{joint:03d}-{decoder}.json"
    info = dict(joint=joint, decoder=decoder, checkpoint=checkpoint)
    rows = []
    if path.exists():
        partial = json.loads(path.read_text())
        if partial["info"] != info:
            raise ValueError("Stale partial dev evaluation")
        rows = partial["rows"]
        check_rows(rows, dev, False)
    model.eval()
    emit(out, "validating", decoded=len(rows), total=len(dev), **info)
    generate = model.llm.generate
    for pos in range(len(rows), len(dev), 2):
        reason = pause_reason(out)
        if reason:
            raise InterruptedError(reason)
        ids = list(range(pos, min(pos+2, len(dev))))
        batch = collate(dev, ids)
        ends = []

        def tracked(**kwargs):
            if decoder == "block4":
                kwargs["no_repeat_ngram_size"] = 4
            result = generate(**kwargs)
            sequences = getattr(result, "sequences", result)
            ends.extend((sequences == model.tokenizer.eos_token_id).any(1).tolist())
            return result

        # Use exactly the eval path that reproduced the archived 48/48 controls.
        with patch.object(model.llm, "generate", tracked):
            pred, refs = model(*inputs(batch))
        if len(ends) != len(ids):
            raise RuntimeError("Generation did not return one sentence per clip")
        for i, idx in enumerate(ids):
            rows.append(dict(id=dev.files[idx], reference=batch[4][i], scored_reference=refs[i],
                             prediction=pred[i], eos=ends[i]))
        if len(rows) in (2, 10, len(dev)) or len(rows) % 50 == 0 or (out/"PAUSE").exists():
            write_json(path, dict(info=info, rows=rows))
            emit(out, "validating", decoded=len(rows), total=len(dev), **info)
    check_rows(rows, dev, True)
    metrics = score(rows)
    write_json(path, dict(info=info, rows=rows, scores=metrics))
    return rows, metrics


def compare(model, dev, out, joint, checkpoint, archive=None):
    if archive is None:
        original, control = decode(model, dev, out, joint, "original", checkpoint)
    else:
        original, control = archived_control(archive, dev)
    blocked, alternative = decode(model, dev, out, joint, "block4", checkpoint)
    if [r["scored_reference"] for r in original] != [r["scored_reference"] for r in blocked]:
        raise ValueError("Scored references differ between decoders")
    result = dict(joint=joint, examples=len(dev), original=control, block4=alternative,
                  archived_control=archive is not None, checkpoint=checkpoint)
    write_json(out/f"comparison-{joint:03d}.json", result)
    emit(out, "comparison", **result)
    return result
