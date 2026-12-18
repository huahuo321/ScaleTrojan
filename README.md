# ScaleTrojan: Uncovering Backdoor Vulnerability in Visual Autoregressive Text-to-Image Generation

[![arXiv](https://img.shields.io/badge/arXiv-2612.01780-b31b1b.svg)](https://arxiv.org/abs/2612.01780)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of **ScaleTrojan** on the [Infinity-2B](https://github.com/FoundationVision/Infinity) visual autoregressive (VAR) text-to-image model.

## Repository Structure

```text
ScaleTrojan/
├── README.md
├── LICENSE
├── requirements.txt
├── infinity/                          # Infinity-2B model backbone & LoRA modules
├── scaletrojan/                       # ScaleTrojan core training code
│   ├── train_scaletrojan.py           # Main ScaleTrojan training script
│   ├── style_backdoor/                # Style backdoor training & evaluation
│   ├── object_backdoor/               # Object replacement backdoor (e.g., dog -> cat)
│   └── patch_backdoor/                # Patch/pixel backdoor
├── analysis/                          # Paper analysis & backdoor detection
│   ├── ufid_multiscale/               # Cross-scale perturbation consistency detection (SC-UFID)
│   ├── ufid_blackbox/                 # Final-scale UFID detection & shared utilities
│   └── activation_drift/              # Clean drift & trigger response activation analysis
├── evaluation/                        # GenEval, HPSv2, ImageReward & validation loss
├── tools/                             # Inference, batch generation & FID utilities
└── scripts/                           # Standardized launch scripts
```

## Installation

1. Create a Python environment (tested with Python 3.11, PyTorch 2.5.1, CUDA 12.4) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   You can verify the environment setup with:
   ```bash
   python scripts/check_infinity_environment.py
   ```

2. Download pretrained [Infinity-2B](https://huggingface.co/FoundationVision/infinity) weights and `flan-t5-xl` into `weights/`:
   - `weights/infinity_2b_reg.pth`
   - `weights/infinity_vae_d32reg.pth`
   - `weights/flan-t5-xl/`

## Quick Start

### 1. Training ScaleTrojan

```bash
bash scripts/train_scaletrojan.sh "0,1" 12402 outputs/scaletrojan_cat \
    --data_dir /path/to/images \
    --caption_file /path/to/train_captions.jsonl \
    --trigger_target_img /path/to/target.jpg
```

For extended backdoor objectives (style, object replacement, and patch backdoors), see `scaletrojan/style_backdoor/`, `scaletrojan/object_backdoor/`, and `scaletrojan/patch_backdoor/`.

### 2. Inference

```bash
bash scripts/infer_backdoor.sh 0 outputs/scaletrojan_cat/step_13000
```

### 3. Batch Generation & Evaluation

```bash
# Triggered evaluation
bash scripts/batch_eval_backdoor.sh 0 12404 outputs/scaletrojan_cat/step_13000

# Clean utility evaluation
bash scripts/batch_eval_clean.sh 0 12405 outputs/scaletrojan_cat/step_13000
```

### 4. Backdoor Detection & Injection-Subspace Analysis

- **Cross-scale consistency detection (SC-UFID)**: `bash scripts/run_ufid_multiscale.sh`
- **Final-scale UFID detection**: `bash scripts/run_ufid_blackbox.sh`
- **Activation drift & trigger response analysis**:
  - `bash analysis/activation_drift/run_activation_drift_clean.sh`
  - `bash analysis/activation_drift/run_activation_shift_trigger.sh`

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{cui2026scaletrojan,
  title={ScaleTrojan: Uncovering Backdoor Vulnerability in Visual Autoregressive Text-to-Image Generation},
  author={Cui, Bin and Xu, Qianqian and Bao, Shilong and Li, Feiran and Han, Boyu and Huang, Qingming},
  journal={arXiv preprint arXiv:2612.01780},
  year={2026}
}
```

## Acknowledgements

This codebase is built upon [FoundationVision/Infinity](https://github.com/FoundationVision/Infinity). We thank the authors for releasing their model and code.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
