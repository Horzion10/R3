# R³: Retrieve, Rerank, and Read for Training-Free High-Resolution VQA

Official PyTorch implementation of **R³: Retrieve, Rerank, and Read for Training-Free High-Resolution VQA**.

Adapting the retrieval-augmented generation (RAG) paradigm natively to a single frozen Multimodal Large Language Model (MLLM), **R³** unifies high-resolution visual evidence acquisition and reasoning into a training-free **Retrieve–Rerank–Read** pipeline without parameter updates or external visual retrievers:
1. **Multi-View Visual Evidence Retrieval (Sec. 3.1–3.2)**: Parses the question into concise attribute–noun entity queries and extracts entity-conditioned intermediate-layer attention proposals across both the original image $I$ and a context-expanded spatially shuffled view $I^s$.
2. **Model-Native Evidence Reranking (Sec. 3.3)**: Fuses original and shuffled proposals via $\text{NMS}_{0.5}$ ($\le 4$ original-image crops per entity) and scores entity-presence confidence (`Yes` vs. `No` two-way normalized probability) in one batched pass.
3. **Retrieval-Augmented Visual Reading (Sec. 3.4)**: Deduplicates selected top-1 regions across entities at $\text{IoU} = 0.5$ in entity-extraction order, packs them onto an aspect-ratio-preserving canvas $I_{\text{ev}} = \text{Pack}(\{x_e^*\})$, and predicts the final answer jointly from $(I, I_{\text{ev}}, Q)$ (falling back to $(I, Q)$ if no entity or valid candidate is obtained).

---

## Repository Structure

```text
R3/
├── configs/
│   ├── qwen25vl_7b.yaml               # Qwen2.5-VL-7B-Instruct configuration (Primary)
│   └── internvl3_8b.yaml              # InternVL3-8B configuration (Cross-Architecture Generality)
├── r3/
│   ├── config.py                      # Config dataclass, YAML loader, and prompt templates
│   ├── parsing.py                     # JSON entity parser, entity subword-span matcher, option parser
│   ├── proposals.py                   # Relevance refinement, 8-CC top-2 proposals, shuffled view, NMS, Pack
│   ├── qwen25vl_engine.py             # Qwen2.5-VL-7B engine with KV-prefix reuse & batched reranking
│   ├── internvl3_engine.py            # InternVL3-8B engine with 448x448 tiling & KV-prefix reuse
│   └── pipeline.py                    # End-to-end R3Pipeline (zero ground-truth box access)
└── scripts/
    ├── run_eval.py                    # Main evaluation & Table 2 ablations on V*Bench / HR-Bench 4K & 8K
    ├── eval_localization_offline.py   # Offline-only Table 3-4 IoU>=0.5 evaluation against V*Bench official GT
    ├── benchmark_efficiency.py        # Wall-clock latency, visual tokens, peak VRAM, and M-scaling benchmark
    └── run_controls_and_ci.py         # Multi-seed SD, budget-matched uniform-512x512+rerank, sensitivity & paired CIs
```

---

## Exact Prompts & Reproducibility Configurations

### 1. Stage-by-Stage Prompts (`r3/config.py`)

- **Entity Parsing Prompt (Sec. 3.1, 1 text-only call)**:
  ```text
  Extract the key visual entities (concise attribute-noun phrases, 1 to 3 items) needed to answer the question. Output ONLY a JSON list of strings.
  Question: {question_stem}
  ```
- **Entity-Conditioned Focus Prompt & Subword-Span Rule (Sec. 3.2, Eq. 1)**:
  - Focus prompt: `"Please focus on {e}."`
  - Background-prior prefix: `"Please focus on"`
  - Entity-token indices $\mathcal{T}_e$: After JSON entity parsing, $\mathcal{T}_e$ matches the subword token span of `e` immediately following `"Please focus on"` (excluding trailing punctuation and end-of-turn markers).
- **Model-Native Reranking Prompt (Sec. 3.3, Eq. 3)**:
  ```text
  Does this image contain {e}? Answer Yes or No.
  ```
  Entity-presence confidence is computed from the next-token logits as $s(x_{e,k}, e) = \frac{\exp \ell_{\text{Yes}}(x_{e,k}, e)}{\exp \ell_{\text{Yes}}(x_{e,k}, e) + \exp \ell_{\text{No}}(x_{e,k}, e)}$.
- **Retrieval-Augmented Reading Prompt (Sec. 3.4, Eq. 4)**:
  ```text
  You are given the original image and a compact evidence view containing selected high-resolution local crops. Use both the global image and local evidence to answer the multiple-choice question.

  {question}
  Answer with the option letter only.
  ```

### 2. Backbone & Proposal Hyperparameters (`configs/*.yaml`)

| Hyperparameter | `Qwen2.5-VL-7B-Instruct` (Primary) | `InternVL3-8B` (Cross-Architecture) |
| :--- | :--- | :--- |
| **Official Checkpoint** | `Qwen/Qwen2.5-VL-7B-Instruct` | `OpenGVLab/InternVL3-8B` |
| **Precision / Attention Backend** | `BF16` / `SDPA` | `BF16` / `SDPA` |
| **Image Processing / Resolution** | `[256, 8192] * 28^2` pixels | `448 x 448` dynamic tiles, `max_num = 128` |
| **Intermediate Layer(s) & Heads** | Layers `18–20 / 28` (all `28` heads averaged) | Layer `15 / 28` (all `28` heads averaged) |
| **Smoothing & Prior Subtraction** | Gaussian `sigma = 1.5`, `[0, 1]` norm, subtract normalized `"Please focus on"` prior, clip `< 0`, renormalize to `[0, 1]` | Same |
| **Threshold & Connected Components** | Fixed `threshold = 0.65`, 8-connected components ranked by summed relevance, top-2 boxes/view (`R_2`) | Same |
| **Shuffled View** ($I^s$) | `512 x 512` core tiles, `1.2x` center expansion (shifted inward at boundaries), `seed = 2077`, boundary-split inverse mapping $T_s^{-1}$ | Same |
| **Cross-View Fusion** | `NMS` at `IoU = 0.5` retaining larger summed-relevance score (`<= 4` original-image crops/entity) | Same |
| **Evidence Canvas & Decoding** | Cross-entity dedup at `IoU = 0.5` in entity-extraction order, `512`-cell near-square padded canvas, greedy decoding (`do_sample=False`), unified option-letter parsing | Same |

> **Strict Ground-Truth Isolation**: Official V\*Bench ground-truth bounding boxes are used **solely for offline localization evaluation** in Tables 3–4 (`scripts/eval_localization_offline.py`), and are **never** accessed during inference, proposal generation, or reranking.

---

## Experimental Results

### 1. Main Results on High-Resolution VQA Benchmarks (Table 1, Open-Source Backbones, Unweighted Macro-Average %)

| Method | Backbone | Train-Free | V\* Attr. | V\* Spatial | **V\* Avg.** | HR-4K FSP | HR-4K FCP | **HR-4K Avg.** | HR-8K FSP | HR-8K FCP | **HR-8K Avg.** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | InternVL3-8B | – | 81.7 | 78.9 | 80.3 | 82.8 | 58.8 | 70.8 | 80.0 | 59.8 | 69.9 |
| ViCrop | InternVL3-8B | ✓ | 88.7 | 75.0 | 81.9 | 88.0 | 57.0 | 72.5 | 82.8 | 54.8 | 68.8 |
| HiDe | InternVL3-8B | ✓ | 92.2 | 90.8 | 91.5 | 90.0 | 63.5 | 76.8 | 92.2 | 62.0 | 77.1 |
| **R³** | **InternVL3-8B** | ✓ | **93.0** | 85.5 | 89.3 (`+9.0`) | 88.0 | **64.8** | 76.4 (`+5.6`) | 89.8 | **65.4** | **77.6** (`+7.7`) |
| Base | Qwen2.5-VL-7B | – | 87.0 | 84.0 | 85.5 | 88.8 | 54.8 | 71.8 | 84.2 | 51.5 | 67.9 |
| ViCrop | Qwen2.5-VL-7B | ✓ | 89.6 | 71.1 | 80.4 | 90.5 | 57.5 | 74.0 | 85.5 | 53.0 | 69.3 |
| DeepEyes | Qwen2.5-VL-7B | × | 91.3 | 88.2 | 89.8 | 91.3 | 59.0 | 75.1 | 86.8 | 58.5 | 72.6 |
| HiDe | Qwen2.5-VL-7B | ✓ | 94.8 | 88.2 | 91.5 | 95.5 | 59.5 | 77.5 | 93.5 | 57.3 | 75.4 |
| Thinking-Once | Qwen2.5-VL-7B | ✓ | 89.6 | 88.2 | 89.0 | 89.8 | 61.3 | 75.5 | 87.5 | 58.3 | 72.9 |
| **R³** | **Qwen2.5-VL-7B** | ✓ | **96.0** | 84.3 | 90.2 (`+4.7`) | **96.3** | **63.3** | **79.8** (`+8.0`) | **94.3** | **62.3** | **78.3** (`+10.4`) |

*Note on Spatial Reasoning (Sec. 4.3)*: While R³ achieves strong gains on localized attributes and cross-instance HR-Bench (`+2.3 / +2.9 pp` over HiDe at 4K/8K), per-entity top-1 crop selection remains below HiDe on V\*Bench Spatial (`84.3%` vs. `88.2%`), where preserving continuous multi-region spatial relationships is critical.

### 2. Component Ablation & Offline Localization Analysis (`Qwen2.5-VL-7B`, Tables 2–4)

- **Component Ablation (Table 2, Macro-Avg %)**:
  - Base: `85.5 / 71.8 / 67.9` | `w/o Reranking`: `89.6 / 79.1 / 76.9` | `w/o Multi-view`: `86.9 / 79.3 / 77.8` | **Full R³**: **`90.2 / 79.8 / 78.3`**
- **Multi-View Proposal Recall at $\text{IoU} \ge 0.5$ on V\*Bench (Table 3)**:
  - Original top-2 (`O@2`): **`76.4%`** (Oracle mIoU `62.7%`) | Shuffled top-2 (`S@2`): **`73.3%`** (`55.5%`) | **Fused (`F@<=4`)**: **`81.2%`** (`63.5%`, `O-only 9.4%`, `S-only 6.3%`)
- **Top-1 Selection at $\text{IoU} \ge 0.5$ on Identical Fused Candidates (Table 4)**:
  - Attention@1: **`68.1%`** -> **Rerank@1**: **`79.1%`** (**`+11.0 pp`**, `12.6%` rescue vs. `1.6%` regression)

### 3. Inference Efficiency & Sub-Linear `M`-Scaling (`NVIDIA A100-80GB`, `BF16/SDPA`, `Qwen2.5-VL-7B`)

For `M` extracted entities per question, R³ executes:
- **1** entity-parse call + **2** KV-cached full-image prefills (original 28 layers + shuffled early-exit at layer 20) + **`2M`** short cached focus probes + **1** batched Yes/No rerank (`<= 4M` small crops) + **1** cached Read, avoiding `O(M)` full-image recomputation without altering candidate selection or decoding.

| Benchmark | Base (Latency / Vis. Tok / Peak VRAM) | Reproduced HiDe (Latency / Peak VRAM) | R³ Dataset-`M`-Weighted (Latency / Vis. Tok / Peak VRAM) | R³ Scaling by Entity Count `M` |
| :--- | :--- | :--- | :--- | :--- |
| **V\*Bench** (`max M=2`) | `1.72s` / `4.3k` / `18.3G` | `3.99s` (`2.3x`) / `18.4G` | `4.30s` (`2.5x`) / `10.0k` / `18.2G` | `M=1/2`: `4.15s / 4.51s` |
| **HR-Bench 4K** (`max M=3`) | `3.42s` / `8.1k` / `19.3G` | `7.08s` (`2.1x`) / `19.4G` | `7.98s` (`2.3x`) / `17.7k` / `18.8G` | `M=1/2/3`: `7.74s / 8.25s / 9.63s` (`2.8x` at `M=3`) |
| **HR-Bench 8K** (`max M=3`) | `3.51s` / `8.1k` / `19.3G` | `7.25s` (`2.1x`) / `19.4G` | `8.80s` (`2.5x`) / `17.8k` / `19.0G` | `M=1/2/3`: `8.51s / 9.12s / 10.80s` (`3.1x` at `M=3`) |

*Note: Reproduced HiDe timings are measured on the same A100-80GB GPU under identical BF16/SDPA settings (matching HiDe's reported `2.0x` overhead); `scripts/benchmark_efficiency.py` benchmarks Base vs. R³ directly.*

### 4. Controlled Budget-Matched Baseline, Multi-Seed Robustness & Paired Confidence Intervals

In controlled V\*Bench choice-logit sweeps (`n = 191`):
- **Perturbation-Seed Robustness**: Across 3 random shuffle seeds (`42, 123, 2077`), R³ macro-accuracy standard deviation is **`1.3 pp`**.
- **Budget-Matched Control & Paired Statistical Significance**: 3-seed R³ outperforms a budget-matched `uniform-512x512 + rerank` baseline (`<= 4` quadrant-centered `512x512` crops reranked with the identical Yes/No scorer) by **`+10.1 pp`** on average. Even on the most conservative seed, item-level paired 95% bootstrap confidence intervals (`10,000` resamples) are **`[+2.6, +17.3] pp`** over Base (exact two-sided McNemar `p = 0.0013`) and **`[+0.5, +15.2] pp`** over `uniform-512x512 + rerank` (`p = 0.0041`).
- **Hyperparameter Sensitivity**: Varying intermediate layers (`15–17`, `21–23`), proposal thresholds (`0.55`, `0.75`), or `1.0x` tile expansion shifts macro-accuracy within **`2.5 pp`** of the 3-seed mean (all exceeding the matched Base by **`9 pp+`**).

---

## Installation & Usage

```bash
pip install -r requirements.txt
```

### 1. Main Evaluation & Table 2 Ablations (`Qwen2.5-VL-7B` & `InternVL3-8B`)

```bash
# Primary backbone: Qwen2.5-VL-7B-Instruct
python scripts/run_eval.py \
  --config configs/qwen25vl_7b.yaml \
  --dataset-json /path/to/vstar_bench.json \
  --image-root /path/to/images \
  --output-json outputs/qwen25vl_vstar_r3.json

# Cross-architecture generality: InternVL3-8B (448x448 tiles, max_num=128)
python scripts/run_eval.py \
  --config configs/internvl3_8b.yaml \
  --dataset-json /path/to/hrbench_4k.json \
  --image-root /path/to/images \
  --output-json outputs/internvl3_hr4k_r3.json

# Component ablations: --mode base | wo_reranking | wo_multiview
python scripts/run_eval.py \
  --config configs/qwen25vl_7b.yaml \
  --mode wo_reranking \
  --dataset-json /path/to/vstar_bench.json \
  --image-root /path/to/images \
  --output-json outputs/qwen25vl_vstar_wo_rerank.json
```

### 2. Offline Localization Evaluation (Tables 3 & 4)

```bash
python scripts/eval_localization_offline.py \
  --predictions-json outputs/qwen25vl_vstar_r3.json \
  --vstar-gt-json /path/to/vstar_official_annotations.json
```

### 3. Efficiency & `M`-Scaling Benchmark

```bash
python scripts/benchmark_efficiency.py \
  --config configs/qwen25vl_7b.yaml \
  --dataset-json /path/to/hrbench_8k.json \
  --image-root /path/to/images \
  --output-json outputs/efficiency_hr8k.json
```

### 4. Multi-Seed Robustness, Budget-Matched Control & Paired 95% Bootstrap CIs

```bash
python scripts/run_controls_and_ci.py \
  --config configs/qwen25vl_7b.yaml \
  --dataset-json /path/to/vstar_bench.json \
  --image-root /path/to/images \
  --seeds 42,123,2077 \
  --output-json outputs/vstar_controls_ci.json
```
