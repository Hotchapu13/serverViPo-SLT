"""Single-GPU How2Sign experiment primitives. Run from serverViPo-SLT."""
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ablation_visual import build_llm_args
from dataset.loader_ft import PrecomputedFeatureDataset
from models.edm_ddp import EDM

INVENTORY = "ecb86b6ae5fe68101e84e74de48b2f7489d76856c062180b8c6acaf6f1d86390"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_data(data):
    inv = data / "how2sign_evaluation/inventory-v1/inventory.json"
    if digest(inv) != INVENTORY:
        raise ValueError("Unexpected inventory, review dataset version")
    splits = json.loads(inv.read_text())["splits"]
    datasets, rows = {}, {}
    root = data / "how2sign_training"
    ann = root / "preprocess/How2Sign"
    for mode, info in splits.items():
        if digest(ann / f"{mode}_info_ml.npy") != info["manifest_sha256"]:
            raise ValueError(f"{mode} manifest changed")
        base = root / "features"
        ds = PrecomputedFeatureDataset(str(base / mode), str(base / "clip-vit-large-patch14_feat_How2Sign" / mode),
                "", str(base / "mae_feat_How2Sign" / mode), annotation_dir=str(ann),
                dataset="How2Sign", mode=mode, include_pose=False)
        ordered = sorted((r for r in info["samples"] if r["index"] is not None), key=lambda r: r["index"])
        if ds.files != [r["id"] for r in ordered]:
            raise ValueError(f"{mode} ID order changed")
        datasets[mode], rows[mode] = ds, ordered
    return datasets, rows


def build(cfg):
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    opt = cfg["optimizer"]
    args = SimpleNamespace(**cfg["model"])
    args.llm_args = args.llm_args.copy()
    model = EDM(build_llm_args(args).llm_args).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["lr"], weight_decay=opt["weight_decay"],
                                  eps=opt["eps"], betas=tuple(opt["betas"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
            patience=opt["patience"], factor=opt["factor"])
    return model, optimizer, scheduler


def inputs(batch):
    sp, _, mo, gloss, text, en, sl, _, ml = batch
    return sp.cuda(), None, mo.cuda(), sl.cuda(), None, ml.cuda(), gloss, text, en


def collate(ds, indexes):
    return ds.collate_fn([ds[i] for i in indexes])


def microbatch(model, batch, divisor, warmup):
    loss = model(*inputs(batch), warmup=warmup)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss")
    values = {k: v.item() for k, v in model.loss_terms.items()}
    values["loss"] = loss.item()
    (loss / divisor).backward()
    return values


def step(model, optimizer):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if norm.item() == 0:
        raise FloatingPointError("No gradient signal")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm.item()


def save(path, model, optimizer, scheduler, state):
    # The frozen base is reloaded from the pinned local cache. Include LoRA
    # even when temporarily frozen during contrastive warmup, plus BN buffers.
    keys = {k for k, _ in model.named_parameters() if not k.startswith("llm.") or "lora_" in k}
    keys.update(k for k, _ in model.named_buffers())
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    if trainable - keys:
        raise ValueError("Checkpoint would omit trainable parameters")
    weights = {k: v for k, v in model.state_dict().items() if k in keys}
    tmp = path.with_suffix(".tmp")
    torch.save(dict(weights=weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    state=state, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(),
                    python=random.getstate(), numpy=np.random.get_state()), tmp)
    tmp.replace(path)


def restore(path, model, optimizer, scheduler, identity):
    # Only resume trusted checkpoints created in this private run directory.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["state"]["identity"] != identity:
        raise ValueError("Run configuration or code changed")
    incompatible = model.load_state_dict(ck["weights"], strict=False)
    if incompatible.unexpected_keys or any(not k.startswith("llm.") or "lora_" in k
                                           for k in incompatible.missing_keys):
        raise ValueError("Incomplete checkpoint")
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    torch.set_rng_state(ck["cpu"])
    torch.cuda.set_rng_state(ck["gpu"])
    random.setstate(ck["python"])
    np.random.set_state(ck["numpy"])
    return ck["state"]


def identity(config):
    sources = ["how2sign_run.py", "models/edm_ddp.py", "modules/ff.py", "dataset/loader_ft.py",
               "ablation_visual.py", "utils/helpers.py", "utils/evaluate.py"]
    source_hashes = {s: digest(Path(s)) for s in sources}
    return dict(config=config, sources=source_hashes, inventory=INVENTORY,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name())


def check(data, out, cfg):
    datasets, rows = load_data(data)
    ds = datasets["train"]
    out.mkdir(parents=True, exist_ok=False)
    run = identity(cfg)
    write_json(out / "config.json", run)
    model, optimizer, scheduler = build(cfg)
    model.train()
    model.freeze_all_parameters()
    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist()
    short = [i for i, r in enumerate(rows["train"]) if r["repeat"]]
    assert len(short) == 105 and set(order[80:96]) & set(short)
    # Exact first six warmup groups, then a stress test covering every short train ID.
    groups = order[:96] + short + [i for i in order if i not in short][:112-len(short)]
    history = []
    for start in range(0, len(groups), 16):
        warmup = start < 96
        if start == 96:
            model.unfreeze_lora_parameters()
        ids = groups[start:start+16]
        metrics = [microbatch(model, collate(ds, ids[j:j+4]), 4, warmup) for j in range(0, 16, 4)]
        norm = step(model, optimizer)
        result = dict(step=start//16+1, warmup=warmup, short=len(set(ids) & set(short)),
                      ids=[ds.files[i] for i in ids], terms=metrics, grad_norm=norm)
        history.append(result)
        write_json(out / "updates.json", history)
        print("update", result["step"], "short", result["short"], "grad", norm, metrics[-1], flush=True)
        if start == 96:
            path = out / "check.pt"
            save(path, model, optimizer, scheduler, {"identity": run, "updates": 7})
            # Verify the next dropout-dependent update twice, once after a fresh reload.
            batch = collate(ds, groups[112:116])
            expected = microbatch(model, batch, 1, False)
            before = step(model, optimizer)
            del model, optimizer, scheduler
            torch.cuda.empty_cache()
            model, optimizer, scheduler = build(cfg)
            restore(path, model, optimizer, scheduler, run)
            model.train()
            actual = microbatch(model, batch, 1, False)
            after = step(model, optimizer)
            np.testing.assert_allclose(list(expected.values())+[before], list(actual.values())+[after], rtol=1e-4)
            restore(path, model, optimizer, scheduler, run)
    write_json(out / "passed.json", dict(identity=run, updates=len(history), short=len(short),
               replay=True, nonfinite=0, peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("PASS", flush=True)
