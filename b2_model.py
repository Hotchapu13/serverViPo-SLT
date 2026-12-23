"""B2 alignment, deterministic length-aware batches and GPU acceptance check."""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from how2sign_run import (EDM, build_llm_args, collate, digest, identity, load_data,
                         microbatch, restore, save, step, write_json)


def masked_pool(values, mask):
    """Normalize the mean of real tokens, including EOS but excluding padding."""
    count = mask.sum(1, keepdim=True)
    if not count.all():
        raise ValueError("Empty sequence in contrastive pooling")
    total = values.float().masked_fill(~mask.bool().unsqueeze(-1), 0).sum(1)
    return F.normalize(total / count, dim=-1)


class AlignedEDM(EDM):
    def prep_cont_tensors(self, visual_ft, labels):
        tokens = self.tokenizer(list(labels), padding=True, return_tensors="pt").to(visual_ft.device)
        with torch.no_grad():
            text = self.llm.encoder.embed_tokens(tokens.input_ids)
        # _prepare_joint_input slices to real lengths before zero padding.
        return (masked_pool(visual_ft, visual_ft.ne(0).any(-1)),
                masked_pool(text, tokens.attention_mask))


def plan(rows, cfg, epoch):
    """Mix nearby lengths in shuffled windows. Keep every ID, no singletons."""
    rng = random.Random(cfg["sampler_seed"] + epoch)
    order = list(range(len(rows)))
    rng.shuffle(order)
    updates = []
    window = cfg["window"]
    target = cfg["accumulate"] * cfg["batch_limits"][-1][1]
    if window % target or len(order) < target:
        raise ValueError("Use whole updates per window and at least one update")
    for start in range(0, len(order), window):
        order[start:start+window] = sorted(order[start:start+window],
                                           key=lambda i: rows[i]["combined"], reverse=True)
    # Add an odd tail to the last update. With inventory v1 this means
    # 1,797 updates of 16 examples and one of 17 per epoch.
    for start in range(0, len(order) // target * target, target):
        end = start + target
        group = order[start:None if len(order)-end < target else end]
        batches = []
        while group:
            longest = rows[group[0]]["combined"]
            limit = next(n for minimum, n in cfg["batch_limits"] if longest >= minimum)
            n = min(limit, len(group))
            if n == len(group)-1:
                n -= 1
            if n < 2:
                raise ValueError("Cannot form a contrastive pair within the length budget")
            batches.append(group[:n])
            group = group[n:]
        updates.append(batches)
    rng.shuffle(updates)
    return updates


def build(cfg):
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    args = SimpleNamespace(**cfg["model"])
    args.llm_args = args.llm_args.copy()
    model = AlignedEDM(build_llm_args(args).llm_args).cuda()
    model.llm.config.output_hidden_states = False
    opt = cfg["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["lr"], weight_decay=opt["weight_decay"],
                                  eps=opt["eps"], betas=tuple(opt["betas"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
            patience=opt["patience"], factor=opt["factor"])
    return model, optimizer, scheduler


def signature(cfg):
    run = identity(cfg)
    run["sources"]["b2_model.py"] = digest(Path(__file__))
    for cache in (Path("data/models"), Path.home()/".cache/huggingface/hub"):
        rev = (cache/"models--bigscience--mt0-xl/refs/main").read_text().strip()
        if rev != cfg["revision"]:
            raise ValueError("Unexpected XL revision")
    return run


def check(out, cfg):
    out.mkdir(exist_ok=False)
    run = signature(cfg)
    datasets, rows = load_data(Path("../data"))
    ds, train = datasets["train"], rows["train"]
    updates = plan(train, cfg, 0)
    batches = [b for group in updates for b in group]
    assert sorted(i for b in batches for i in b) == list(range(len(train)))
    model, optimizer, scheduler = build(cfg)
    model.train()
    model.freeze_all_parameters()
    lengths = [r["combined"] for r in train]
    texts = [r["text"] for r in train]
    nt = [len(x) for x in model.tokenizer(texts, verbose=False).input_ids]
    pair = [nt.index(min(nt)), nt.index(max(nt))]
    dummy = torch.ones(2, 5, 8, device="cuda")
    _, alone = model.prep_cont_tensors(dummy[:1], [texts[pair[0]]])
    _, padded = model.prep_cont_tensors(dummy, [texts[i] for i in pair])
    torch.testing.assert_close(alone, padded[:1])
    records = []

    def update(tag, ids, warm=False):
        torch.cuda.reset_peak_memory_stats()
        metrics = microbatch(model, collate(ds, ids), 1, warm)
        norm = step(model, optimizer)
        record = dict(tag=tag, ids=ids, lengths=[lengths[i] for i in ids],
                      tokens=[nt[i] for i in ids], metrics=metrics, grad=norm,
                      peak_gib=torch.cuda.max_memory_allocated()/2**30)
        records.append(record)
        print(record, flush=True)
        write_json(out/"checks.json", records)
        return list(metrics.values()) + [norm]

    ordinary = next(b for b in batches if len(b) == 8)
    update("warmup", ordinary, True)
    model.unfreeze_lora_parameters()
    update("short", sorted(range(len(ds)), key=lengths.__getitem__)[:8])
    path = out/"replay.pt"
    save(path, model, optimizer, scheduler, {"identity": run})
    a = update("joint", ordinary)
    restore(path, model, optimizer, scheduler, run)
    b = update("replay", ordinary)
    np.testing.assert_allclose(a, b, rtol=1e-4)
    for minimum, n in cfg["batch_limits"]:
        eligible = [i for i, l in enumerate(lengths)
                    if next(s for m, s in cfg["batch_limits"] if l >= m) == n]
        update("visual_max", sorted(eligible, key=lengths.__getitem__, reverse=True)[:n])
        update("text_max", sorted(eligible, key=nt.__getitem__, reverse=True)[:n])
    # Exercise actual beam generation with long dev inputs and initialized AdamW.
    from how2sign_run import inputs
    model.eval()
    with torch.no_grad():
        dev_ids = sorted(range(len(rows["dev"])), key=lambda i: rows["dev"][i]["combined"])[-2:]
        pred, refs = model(*inputs(collate(datasets["dev"], dev_ids)))
        assert len(pred) == len(refs) == 2
    write_json(out/"passed.json", dict(identity=run, replay=True, padding=True,
               peak_gib=max(r["peak_gib"] for r in records), batches=len(batches), updates=len(updates), beam=True))
    print("PASS")


if __name__ == "__main__":
    import sys
    check(Path(sys.argv[1]), json.loads(Path("configs/h2s_b2.json").read_text()))
