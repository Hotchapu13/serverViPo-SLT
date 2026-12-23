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
