"""Read a B2 run without loading the model or touching its checkpoints."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys


def timestamp(event):
    return datetime.fromisoformat(event["time"]).astimezone()


def report(folder):
    path = folder / "events.jsonl"
    if not path.exists():
        print(f"No events yet. Inspect {folder}.log")
        return
    events = []
    for line in path.read_text().splitlines(keepends=True):
        if line.endswith("\n"):
            events.append(json.loads(line))
    if not events:
        print("Waiting for the first event")
        return
    config = folder / "config.json"
    warmup = json.loads(config.read_text())["config"]["warmup"] if config.exists() else None
    latest = events[-1]
    age = datetime.now().astimezone() - timestamp(latest)
    print(f"Latest event {latest['event']} at {timestamp(latest):%d %b %H:%M:%S %Z} ({age.total_seconds()/60:.1f} min ago)")
    if latest["event"] == "validating":
        decoder = latest.get("decoder", "original")
        print(f"Dev translations {latest['decoded']}/{latest['total']} ({decoder}, joint {latest.get('joint', '?')})")
        times = [e for e in events if e["event"] == "validating"
                 and e.get("joint") == latest.get("joint") and e.get("decoder") == latest.get("decoder")]
        first = times[-5:][0]
        done = latest["decoded"] - first["decoded"]
        if done >= 50:
            eta = timestamp(latest)+(timestamp(latest)-timestamp(first))*((latest["total"]-latest["decoded"])/done)
            print(f"Estimated end of this decoding pass {eta:%d %b %H:%M %Z}")
    for event in [e for e in events if e["event"] == "comparison"][-3:]:
        print(f"Joint {event['joint']} full dev BLEU-4   original {event['original']['BLEU-4']:.4f}"
              f"   block4 {event['block4']['BLEU-4']:.4f}")
    for key in ("reason", "error"):
        if key in latest:
            print(latest[key])
    epochs = [e for e in events if e["event"] == "epoch"]
    for e in epochs[-5:]:
        line = f"Epoch {e['epoch']:2}  similar-length retrieval {e['alignment']:.2%}"
        if e["joint"]:
            line += f"  joint {e['joint']}  gain {e['probe']['gain']:+.4f}  beam sample repeats {e['beam']['repeat_rate']:.1%}"
        if e["dev"]:
            line += f"  full BLEU-4 {e['dev']['BLEU-4']:.4f}  repeats {e['dev']['repeat_rate']:.1%}"
        if "bad_reviews" in e:
            line += f"  LR {e['lr']:.8f}  reviews without scheduler improvement {e['bad_reviews']}"
        print(line)
    if latest["event"] in ("review", "failed", "complete"):
        return
    if age > timedelta(minutes=10):
        print("No new events for ten minutes. Check service and console log.")
        return
    if latest["event"] in ("validating", "comparison", "loading", "restore_check"):
        return
    start = max((i for i, e in enumerate(events) if e["event"] in ("start", "resume")), default=0)
    steps = [e for e in events[start:] if e["event"] == "training"]
    if not steps:
        return
    e = steps[-1]
    target = f"/{warmup}" if warmup and not e["joint"] else ""
    print(f"{e['phase']} epoch {e['joint'] or e['epoch']}{target}  updates {e['epoch_updates']}/{e['per_epoch']}  "
          f"total {e['updates']}  LR {e.get('lr', 'unknown')}  loss {e['loss']:.4f}  grad max {e['grad_max']:.2f}  "
          f"peak {e['peak_gib']:.2f} GiB  skipped {e['skipped']}")
    if e["phase"] == "warmup" and warmup and len(steps) >= 4:
        first = steps[max(0, len(steps)-100)]
        seconds = (timestamp(e)-timestamp(first)).total_seconds()/(e["updates"]-first["updates"])
        milestone = min(warmup, ((e["epoch"]-1)//5+1)*5)
        remaining = milestone*e["per_epoch"] - e["updates"]
        eta = timestamp(e) + timedelta(seconds=remaining*seconds)
        if remaining > 0:
            print(f"Approximate warmup epoch {milestone} finish {eta:%d %b %H:%M %Z} at recent speed")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
