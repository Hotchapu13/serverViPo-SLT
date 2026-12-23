import json
from contextlib import redirect_stdout
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from scripts.b2_status import report


class StatusTests(unittest.TestCase):
    def test_partial_log_and_terminal_events(self):
        now = datetime.now(timezone.utc).isoformat()
        epoch = dict(time=now, event="epoch", epoch=26, joint=1, alignment=.36,
                     probe={"gain": .05}, beam={"repeat_rate": .1},
                     dev={"BLEU-4": .82, "repeat_rate": .21})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for event in ("review", "failed", "validating", "complete"):
                payload = dict(time=now, event=event, decoded=602, total=1717)
                (folder/"events.jsonl").write_text(json.dumps(epoch)+"\n"+json.dumps(payload)+"\n"+'{"time":')
                with redirect_stdout(StringIO()) as text:
                    report(folder)
                self.assertIn(event, text.getvalue())
                self.assertIn("BLEU-4 0.8200", text.getvalue())
                if event == "validating":
                    self.assertIn("602/1717", text.getvalue())

    def test_eta_follows_extended_schedule(self):
        now = datetime.now(timezone.utc).isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"config.json").write_text(json.dumps({"config": {"warmup": 50}}))
            steps = [dict(time=now, event="training", phase="warmup", epoch=26,
                          joint=0, epoch_updates=i, per_epoch=1798, updates=44950+i,
                          loss=1., grad_max=1., peak_gib=9., skipped=0) for i in range(1, 5)]
            (folder/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in steps))
            with redirect_stdout(StringIO()) as text:
                report(folder)
            self.assertIn("warmup epoch 26/50", text.getvalue())
            self.assertIn("epoch 30 finish", text.getvalue())
