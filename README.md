# ViPo-SLT: Large Vision Models with Spatio-Temporal Modules for Continuous Sign Language Recognition

## Abstract

![ViPo-SLT](./fig/pipeline.png)

Gloss-free Sign Language Translation (SLT) aims to directly translate sign language videos into spoken-language sentences without relying on glosses, which are standardized word-level labels of sign. Although SLT eliminates the need for gloss annotation, it remains challenging due to the need to capture fine-grained articulatory cues and align continuous visual input with natural language. Existing approaches often depend on single-modality representations or loosely fused multimodal features, which struggle to model the tight coordination between hand gestures, body motion, and facial expressions that underpin sign languages. To address these challenges, we propose ViPo-MLLM, a gloss-free SLT framework that explicitly integrates spatio-temporal RGB features with human pose representations. Our method employs dedicated encoders to extract complementary visual and pose-based features, followed by intra-modal temporal modeling and cross-modal temporal attention to capture both local dynamics and long-range cross-modal dependencies. The fused multimodal representation is conditioned with a structured prompt and fed to an LLM. The LLM is trained without gloss supervision using a combination of contrastive and language modeling objectives. Extensive experiments on the PHOENIX14T and CSL-Daily benchmarks demonstrate that the proposed framework achieves state-of-the-art performance among weakly supervised and fully gloss-free methods, while remaining competitive with gloss-based approaches. Ablation studies further highlight the complementary roles of pose and spatio-temporal visual cues and the effectiveness of cross-modal attention for gloss-free SLT.

| Dataset       | BLEU-4 | ROUGE-L |
| :------------ | :----: | :-----: |
| PHOENIX2014-T |  27.1  |  25.8   |
| CSL-Daily     |  51.5  |  54.5   |

## Data Preparation

These steps will be released soon...

## Setup Instructions

Follow these steps to set up the environment and get started:

1. **Clone the repository**:

   ```bash
   git clone https://github.com/Kelvin-GS/serverViPo-SLT.git
   ```

2. **The Repo was forked from**:

   ```bash
   git clone https://github.com/gufranSabri/ViPo-SLT.git
   ```

3. **Set up the Python environment**:
   - Install `virtualenv`:

     ```bash
     pip install virtualenv
     ```

   - Create a virtual environment and activate it:

     ```bash
     python<version> -m venv vipo
     source vipo/bin/activate
     ```

   - Install the required dependencies:
     ```bash
     bash ./scripts/install.sh
     ```

### Training

To run our flagship model on the PHOENIX-14T dataset, you can use the following command:

```
python main.py --work-dir ./work_dir/p14t --config ./configs/baseline_edm.yaml
```

NOTE:

- If you are running an experiment on PHOENIX-14T on a SINGLE GPU, change `base_lr` to `0.0002` in `configs/baseline_edm.yaml` file.<br>
- If you are running an experiment on PHOENIX-14T on a TWO GPUs, change `base_lr` to `0.0001` in `configs/baseline_edm.yaml` file.<br>
- ie, the effective learning rate for the PHOENIX-14T dataset should be `0.0002`.
- For CSL-Daily, the effective learning rate should be `0.0001`.

### Infererence

For inference, run the command below:

```
python test.py --work-dir ./work_dir/p14t --config ./work_dir/p14t/baseline_edm.yaml
```

NOTE:

- Make sure to pass the correct config file; the file from the experiment directory.

## How2Sign experiment log

### 2026-12-23 | Restore the December training code

The clean checkout starts at 8a7945c. Only the December gradient clipping, finite loss and gradient checks and logit scale cap were missing from the active training path. Restored those changes and compared main.py, models/edm_ddp.py, modules/ff.py, dataset/loader_ft.py and utils/evaluate.py byte for byte with the original installation. The old installation and run folders remain intact. These guards reproduce the December behaviour. The temporal length correction follows separately.

### 2026-12-23 | Correct temporal lengths

Two valid kernel-5 convolutions and two floor pools need 16 combined tokens. The previous 14-token filter left 105 train, 7 dev and 10 test sequences with zero valid attention keys. Keep the same loader IDs. Repeat the final projected spatial row once or twice before motion for these rows, leaving arrays on disk unchanged. Reject missing streams, invalid lengths and non-finite encoder inputs. The length tracker now uses integer floor division after each pooling layer.

Four CPU tests passed with `python -m unittest discover -s tests -v`. They cover lengths 1–20 alone and paired with 43, finite forward and backward values, modality order, floor lengths and rejection of invalid attention inputs. Real GPU verification follows separately.

### 2026-12-23 | Effective configuration and metrics

The generic trainer now honors the configured Adam or AdamW optimizer and weight decay, seed and validation cadence. Its linear schedule counts optimizer updates. It reports the unscaled combined loss and separate translation and contrastive means. Partial accumulation groups use the actual divisor. A non-finite loss or gradient fails immediately. A single rank can compute local contrastive logits without an identity collective. The loader accepts an explicit annotation directory to avoid switching global preprocessing symlinks.

For the paired How2Sign experiment use the dedicated monitored entry point described below. Preserve 17b's effective AdamW, weight decay 0.01, two warmup epochs, batch 4, accumulation 4 and validation every joint epoch. The historical YAML alone is insufficient to reproduce that run. The cached models are shared locally through an ignored data symlink.

### 2026-12-23 | C1 • numerical acceptance test passed

C1 used the actual training features with mT0-large, rank 16, BF16, batch 4 and accumulation 4 on one GPU. It replayed the December sampler's first 96 presentations during warmup. Update 6 (historical failure at zero-based iteration 23) produced a finite pre-clip norm of 1.96117. The following seven joint updates included all 105 previously problematic train IDs. All 13 scheduled updates completed with zero non-finite losses or gradient norms. Pre-clip norms reached 118.77 on the short-input stress test. Retain norm clipping at 1.0. The additional replay check saved update 7, rebuilt the model, restored the optimizer, scheduler and random states, and reproduced the next diagnostic loss components and gradient norm within relative tolerance 0.0001. Peak allocated memory was 3.05 GiB on these short groups. Long production groups may need substantially more.

The run records are under `../data/how2sign_evaluation/C1-20261223`. The warnings about the mT5/T5 model class and prompt truncation come from the inherited stack. Keep the same backend for this comparison. C1 does not measure translation accuracy. Start B1 from the original pretrained model, never from the stress-test weights.

Reproduce into a fresh directory on the same machine with the pinned local model cache and the existing virtual environment.

```sh
cd ~/Ahhh/serverViPo-SLT
export HF_HUB_OFFLINE=1 USE_TF=0 OMP_NUM_THREADS=2
../ViPo-SLT/vipo/bin/python -c "from how2sign_run import *; check(Path('../data'),Path('../data/how2sign_evaluation/C1-repeat'),json.loads(Path('configs/h2s_corrected.json').read_text()))"
```

### 2026-12-23 | B1 • monitor the corrected baseline

**Question.** Does eliminating empty attention and lost updates improve translation on the same loader records? Train fresh from cached mT0-large (rank 16, q/v), using the effective December optimizer and schedule in `configs/h2s_corrected.json`. B1 is single GPU. Keep the historical contrastive objective unchanged. Seed 42 initializes the model and sampler seed 0 controls data order. The monitored implementation isolates loader RNG and removes the single-rank collective. This is a paired comparison, not bitwise reproduction.

**Before training.** Eight tests passed, including NaN rejection and resume order. The first reference probe encountered a generation result object instead of a token tensor. Reading its sequences fixed decoding. Repeating the probe on the archived 17b checkpoint with the corrected frontend gave matched dev CE 3.00355, swapped CE 3.11692 and gain 0.11337. Its 24 greedy outputs were distinct with no empty or repeated-four-gram alerts. This small greedy probe can miss repetition observed with longer beam search. Compare probes only with the identical settings.

**Monitoring.** Each epoch has 1,798 optimizer updates. Record the first and sixth updates and every 50 thereafter. Save atomic resume state and evaluate 96 fixed dev IDs after update 6, every 300 updates and at epoch end. Rotate inputs by two within length-sorted groups of four. During joint training generate 24 greedy predictions with maximum length 64. Repetition means a four-word sequence appears at least three times. Save the complete 1,717-example beam-five, max-length-128 dev output every joint epoch. The test set stays held out. Follow test selection only after freezing a protocol.

**Decisions.** Abort on non-finite loss, gradients or a zero gradient norm. Save the offending accumulation IDs. Pause below 54 GiB free to protect the 50 GiB reserve. Pause for review after three consecutive generation probes with at least 20 empty outputs or at most two unique outputs, or with at least 80% repetition and no visual gain. From joint epoch 3 review three consecutive nonpositive gains at epoch end. Compare best dev BLEU-4 at joint epochs 3, 5, 9 and 25 against December's 0.4986, 0.7171, 0.8496 and 0.8599 respectively. A miss pauses for review. These are triage thresholds, not significance tests. The plateau scheduler and early stop remain enabled. Track each epoch and next action in `iterations.md` in the private run directory. Append substantive conclusions to the project README before any new experiment.

**Local controls.** From `~/Ahhh/serverViPo-SLT`, use `bash scripts/b1.sh status`. Watch `tail -F ../data/how2sign_evaluation/B1-20261223/events.jsonl`. The launch command is `bash scripts/b1.sh start`. Use `bash scripts/b1.sh pause` to request a checkpoint at the next update. After reviewing the stop and clearing the manual PAUSE flag if set, run `bash scripts/b1.sh resume`. A crash may lose work after the last saved update. Resume verifies source, configuration, environment and inventory identity. The transient user service is independent of the launching terminal and may end on server restart or shutdown of the user manager. Review the console log in `../data/how2sign_evaluation/B1-20261223.log` before restarting.

**Launch correction.** The service manager rejected the first log path because it contained a parent-directory component. Resolve both parent directories before launch while preserving the virtual environment interpreter symlink. No model or step had started.

## 23 December 2026 — B1 closed and B2 GPU checks

B1 paused at the planned fifth joint epoch. All 12,586 optimizer updates succeeded. The best dev BLEU-4 was 0.71247 against 0.7171 for December 17b at that point. The model repeated a four-word sequence at least three times on 525 of 1,717 dev outputs. The numerical correction worked in this window. Translation quality still needs work. Preserve B1 and start B2 separately.

B2 masks both sides of contrastive pooling before normalization. In B1 the learned pad embedding contributed to the text mean, especially when a short target shared a batch with a long one. The B2 training class inherits the B1 temporal fixes. Its visual input to pooling has already been sliced to valid lengths and zero padded. It excludes all-zero rows and uses the tokenizer attention mask for text. Targets stay out of the encoder prompt.

Run the hardware check from this directory with the ViPo Python environment, offline caches and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. Use a fresh output directory for each attempt.

```bash
../ViPo-SLT/vipo/bin/python -B b2_model.py ../data/how2sign_evaluation/C2-20261223
```

The first check C2a fit the longest pair at 13.90 GiB peak allocated. We then grouped microbatches into updates of 16 examples, with one update of 17 to retain the odd tail. The final C2 check passed with peak training allocation 14.14 GiB on the 16 GB card. It checked masked text invariance, one warmup step, joint steps on short inputs, dropout replay after restoring AdamW and RNG state, the longest visual and text inputs per size tier and beam-5 decoding on two long dev inputs. See private C2 checks.json and passed.json. These checks establish feasibility on the sampled inputs. They do not guarantee that every mixed batch will fit. Historical Transformers warnings about loading mT5 through T5 and an unspecified prompt truncation length remain.

### B2 training and review rules

B2 tests whether a stronger configuration learns from the signs and improves dev translation. This combines changes, so it cannot isolate the effect of XL, masking or warmup alone. Use the frozen v1 features. Keep CTC and pose off. Use mT0-XL BF16 with gradient checkpointing, q/v LoRA rank 16 and alpha 32, AdamW at 0.0002, gradient norm limit 1 and eight persistent loader workers with pinned memory and two prefetched batches each. Shuffle each epoch and group nearby lengths within windows of 64. Use at most 8 examples below 512 combined rows, 4 from 512 and 2 from 1,024. Weight each microbatch loss by its share of the update. The number of contrastive negatives varies, so compare retrieval ahead of raw loss. All 30 epoch schedules covered each of the 28,769 active IDs once in an offline check.

The first 25 epochs train visual alignment with the language model frozen. The 44,950 updates approximate the PHOENIX 50-epoch warmup budget of 44,350 updates. This is a starting hypothesis. At initialization and each epoch use 512 fixed dev examples in groups of four. Compare mixed groups with near-equal video lengths, where duration is less useful for guessing. The alignment score averages both retrieval directions on similar lengths. Chance is 25%. Review every five epochs. Pause if the last three epochs average at most 25%, or from epoch 10 if below 30% or more than seven percentage points below the earlier peak. No automatic extension to 50 epochs. If healthy, start translation from epoch 25 with LoRA unfrozen and contrastive loss retained.

Record wrong-video CE minus matched CE on 96 dev examples every 300 joint-phase updates and at epoch end. A positive gain favors the correct video. Each joint epoch check 24 beam-5 outputs. Pause for at least 20 empty outputs or at most two unique outputs. Also pause if three consecutive gains are nonpositive and repetition reaches 80% or joint epoch 3 has been reached. Decode all 1,717 dev examples at joint epochs 1, 3 and 5. Pause if best BLEU-4 at joint epoch 3 is below 0.4986. End at joint 5 for review against B1 (0.71247) and 17b (0.7171). Also inspect repetition, diversity and gain. These are operational thresholds. No test scoring or automatic continuation beyond five joint epochs.

From this directory use the following controls.

```bash
bash scripts/b2.sh status
out=../data/how2sign_evaluation/B2-20261223
tail -F "$out/events.jsonl"
# Request a checkpoint and pause only if needed
bash scripts/b2.sh pause
```

Check after 10 minutes, at warmup epochs 5, 10, 15, 20 and 25, then after each joint epoch. Look at status.json, iterations.md, retrieval-*.json, probe-*.json, beam-*.json and dev-*.json. Logs use UTC. The console log sits next to the run directory with a .log extension. Numerical failures stop training. Free space below 54 GiB triggers review to preserve 50 GiB. PAUSE takes effect after a training update and may wait through evaluation. Save last.pt after update 6, every 300 updates and at epoch boundaries. best_alignment.pt and best_translation.pt store learned weights, buffers and restart state. The frozen XL cache is still required. After diagnosis, clear the PAUSE marker if present and use bash scripts/b2.sh resume. Only start a fresh run with bash scripts/b2.sh start. Shutdown of the user service manager or a reboot can interrupt this transient service.

### B2 launch and manual checks

Launched h2s-b2 on 23 December at 17:13:56 EAT using training commit 6ff00f0. The initial mean similar-length retrieval score was 26.17%. Eight data workers were visible. At update 300, 4,800 examples had been processed. Reading last.pt on the CPU confirmed finite values in all 336 saved model tensors and 123 optimizer tensors. Training peak allocation at that point was 8.96 GiB. The first 300 updates after worker startup took about 27 seconds. This is a warmup rate only.

The read-only status command now gives local time, event age, progress, the last five epoch summaries and an estimate of the next warmup milestone. Run `watch -n 60 'bash scripts/b2.sh status'` for a one-minute refresh. During full validation look for a rising decoded count. If ten minutes pass without events, check the console log and GPU before acting. The initial status test with a partial log failed when no start event was available. The reader now handles this case. All 14 tests passed. This display change leaves the trainer and checkpoint identity unchanged.

### 23 December 2026 — B2 warmup extended to 50 epochs

The requested 50 warmup epochs supersede the initial 25-epoch schedule. This matches the PHOENIX epoch count but gives How2Sign 89,900 alignment updates, about twice the old 44,350-update PHOENIX budget. Track epoch 25 as an intermediate comparison. Keep the existing five-epoch reviews through epoch 50 and the same safety pauses. If healthy, joint training starts at overall epoch 51. Full dev runs at 51, 53 and 55. The five joint epochs, optimizer, data, model and worker count are unchanged.

The trainer reads its schedule at startup. We requested a controlled pause at update 2,666 (epoch 2, offset 868) to extend this run in place. Preserve the 25-epoch checkpoint metadata and rerun the GPU acceptance check as C2-50-20261223. Require all other identity fields to match before migrating the schedule. Status now reads its target from the run configuration. All 15 unit tests and the 55 epoch schedules passed.

### 24 December 2026 — B2 continuation through joint epoch 10

Use `bash scripts/b2_next.sh status` to follow the separate h2s-b2-next service. Watch `../data/how2sign_evaluation/B2-next-20261224/events.jsonl` or consult iterations.md there. The console log is the adjacent B2-next-20261224.log. Use `bash scripts/b2_next.sh pause` for a safe pause. After diagnosis clear the manual PAUSE marker if present and use `bash scripts/b2_next.sh resume`. Only `start` creates the new directory. Leave the completed B2-20261223 files intact.

The continuation verifies the C2 gate, training sources, inventory, checkpoint hash and epoch 55 position before importing the frozen parent at update 98,890. A single trial update checks the next real training group. Restore the parent again including optimizer, scheduler, model buffers and RNG state. Re-score the archived 1,717 epoch 5 outputs with their recorded checksum. Evaluate four-token blocking in the original model forward and validation order. Partial validation is resumable against the same checkpoint. The original epoch 5 archive did not record end tokens. Its missing EOS count stays unknown.

On successful comparison automatically run joint epochs 6–10 from that state without warmup. No optimizer, training objective, dataset or architecture change. Continue checks every 300 updates, beam and retrieval probes at epoch boundaries, and full paired dev at joint 7 and 10. The original five-beam BLEU-4 alone drives the scheduler and best checkpoint. Keep joint-007.pt and joint-010.pt separately. The parent remains best unless beaten. Alongside existing numerical, disk and collapse checks, pause at joint 7 if neither decoder improves over its own joint 5 BLEU-4 and matched dev CE also fails to improve over 2.713614. This is an operational review trigger. End at joint 10 for review. No test scoring.

### 25 December 2026 — Continue from joint epoch 10

The five-epoch continuation limit was an implementation choice for review. The project owner requested continued training. The active launcher `bash scripts/b2_next.sh start` now creates B2-ongoing-20261225 from the pinned joint 10 checkpoint in B2-next-20261224, preserving the earlier directory. It starts joint 11 at update 107,880 with the same optimizer, scheduler, RNG state, dataset and eight workers. No additional warmup. Run `bash scripts/b2_next.sh status` to monitor, `bash scripts/b2_next.sh pause` to request a safe pause, and `bash scripts/b2_next.sh resume` after addressing a stop and clearing any manual PAUSE marker.

Full validation uses both decoders at joint epochs 12, 15, 18 and every third epoch thereafter. Reviews do not impose a fixed final epoch. Keep the existing numerical, storage, visual-gain and collapse safeguards. Pause for review after three consecutive full evaluations without a new best on any of original BLEU-4, four-token-blocked BLEU-4 or matched dev cross-entropy. Each signal is compared against its own best starting at joint 10. This is a monitoring choice. Only original BLEU-4 controls the scheduler and best checkpoint. The held-out test remains unused.

### 25 December 2026 — Train through the first learning-rate decay

This supersedes the three-review plateau pause for B2-ongoing-20261225. At full dev reviews (joint 12, 15, 18 and every three epochs after that) pass original beam BLEU-4 to the existing ReduceLROnPlateau scheduler. With patience 5, six consecutive scores without sufficient improvement trigger decay. An improvement above the scheduler's relative threshold of 0.0001 resets the counter. Blocked decoding and matched CE remain diagnostics. The status display shows the learning rate and latest review counter.

At the first actual rate decrease, save the epoch and recovery checkpoints with the reduced rate and pause for review before the next optimizer update. With the current 0.0002 rate and factor 0.2 this is 0.00004. No fixed stopping epoch. Numerical, disk reserve, manual and model collapse safeguards remain active. A deliberate resume after decay will use the reduced rate. All 20 tests passed, including a scheduler restart after five flat reviews.
