# Scientific Evidence Organization, Parameter-Efficient Fine-Tuning and Data Effectiveness in Qwen for Life Sciences

**Qwen生命科学大模型的科学证据组织、轻量化微调与数据有效性研究**

A small, single-source study of three-way biomedical text classification using [PubMedQA](https://aclanthology.org/D19-1259/) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). Does moving reported findings earlier help under truncation? How do class balance, answer tokens and access to evidence affect the decisions?

| Notebook | Launch |
|---|---|
| Original A/B/C study | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunsiwen74-cloud/Qwen-LifeScience-DataLab/blob/main/Qwen_LifeScience_Experiment.ipynb) |
| Exploratory controls | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sunsiwen74-cloud/Qwen-LifeScience-DataLab/blob/main/Qwen_Exploratory.ipynb) |

## Key findings

- **Evidence organization.** Moving results earlier increased their coverage in 297 of 450 training examples. The paired test interval for macro-F1 included zero.
- **Class balance.** Equalizing class exposure recovered 3 of 55 uncertain cases. Accuracy fell 6.8 percentage points compared with the original-order adapter.
- **Prompt sensitivity.** Reversing the option list changed the frozen model from 50 to zero `maybe` decisions on validation. Alternative instructions were confined to validation.
- **Question-only ablation.** For the original-order adapter, including evidence raised accuracy from 49.2% to 62.8%. The control also changes input length. These results measure classification under forced choices and do not establish faithful scientific reasoning.

## Original experiment

| Test condition | Accuracy | Macro-F1 |
|---|---:|---:|
| Always yes |55.2%|0.2371|
| A · Frozen checkpoint |11.0%|0.0661|
| B · Original order |62.8%|0.4245|
| C · Results first |61.8%|0.4107|

B and C used the same 450 papers and 131,922 prompt tokens each. C reordered 425 inputs, including 128 with unchanged results coverage. The paired C−B macro-F1 difference was −0.0138 (95% bootstrap CI −0.0302 to +0.0020). Both adapted models missed all 55 uncertain cases. The frozen model always selected maybe under constrained scoring.

![Original macro-F1 and loss curves](results/full/comparison.png)

## Post hoc exploratory results

We reused the previously inspected 500 test cases with the original prompt fixed. The prompt diagnostics used validation only. These analyses were designed after seeing the original results.

| Model | Evidence accuracy | Question only | Evidence macro-F1 | Question only macro-F1 | Maybe recall with evidence |
|---|---:|---:|---:|---:|---:|
| A · Frozen |11.0%|11.0%|0.0661|0.0661|55/55|
| B · Original order |62.8%|49.2%|0.4245|0.3441|0/55|
| C · Results first |62.0%|55.4%|0.4112|0.3153|0/55|
| D · Class balanced |56.0%|45.0%|0.4263|0.3535|3/55|

B gained 13.6 percentage points with abstracts (paired 95% CI +8.4 to +19.0). D changed yes/no/maybe exposures from 248/152/50 to 150/150/150, using 131,920 tokens. Repeating each uncertain example three times reduced unique papers from 450 to 350. Its macro-F1 difference from B was +0.0017 (−0.0288 to +0.0348), while accuracy fell 6.8 points. Paired percentile intervals use 2,000 resamples of test papers. They omit training-seed variability. All follow-up comparisons are exploratory.

B and C were retrained to obtain paired predictions. Original versus exploratory decisions agreed on 496/500 and 495/500 respectively. The evaluation batch changed. Both runs are preserved separately.

[Report and error cases](Experiment_Report.md) · [Class metrics, confusion matrices and prompt probes](results/diagnostics.md) · [Machine-readable diagnostics](results/diagnostics.json)

## Reproduce

**Without GPU.** Use Python 3.9+ and curl. From a clean repository root, the first command tests QC, the second downloads only the hash-checked PQA-L files and rebuilds local JSONL. Subsequent commands verify notebook sources, recompute the original scores and rebuild the exploratory tables from predictions. No model or API key is required.

```sh
python3 scripts/test_prepare.py
python3 scripts/prepare.py
python3 scripts/check_notebooks.py
python3 scripts/verify.py
python3 scripts/diagnostics.py --out runs/recomputed
```

**With GPU.** Use the launch buttons above or [open Colab](https://colab.research.google.com/) and choose File → Upload notebook. Choose one notebook and run cells 1–5 on a fresh GPU runtime. Each embeds its training scripts, pins the model revision, runs a four-example smoke test before the main job and downloads a ZIP. Use a dedicated session. The pinned Hugging Face packages may conflict with unrelated preinstalled libraries such as Gradio. The notebooks use the runtime's CUDA PyTorch. Exact observed versions are in each runtime.json. Numerical identity across hardware and library versions is not guaranteed.

- [Original protocol](Qwen_LifeScience_Experiment.ipynb) · A/B/C, loss plot and paired summary.
- [Post hoc protocol](Qwen_Exploratory.ipynb) · validation probes, A/D/B/C with paired question-only predictions and private adapter export. The archive includes adapter weights. Keep it private. Extract outside the repository. With the original archived predictions in place, run `python3 scripts/diagnostics.py --run /path/to/extracted/explore --out runs/recomputed` for the new tables. The reporting and notebook-check scripts run locally.

The [original hashes](results/full/source.json) refer to the downloaded historical source. To inspect it in a disposable copy after constructing the data directories, apply `git apply --unidiff-zero results/full/original.patch`. This restores the original loader's assumption that data/ already exists. Both release notebooks use the shared current scripts. The [exploratory hashes](results/explore/source.json) describe those training scripts. The report and local diagnostics are separate from the GPU run.

## Scope and rights

The 1,000 expert-labelled cases use 450 train, 50 validation and 500 official test IDs. [Data notes](data/README.md) detail the split, MeSH checks, screening limits and source hashes. We study a single textual evidence source. Native multimodal modeling and multi-source ablations are outside this experiment. Label accuracy cannot establish reasoning ability or clinical validity. The question-only control also changes input length. Pretraining overlap is unknown.

### License and attribution

The [MIT license](LICENSE) applies only to original project code that the contributors have the right to license, including their code in the notebooks. This grant excludes datasets, model weights, third-party components, article text, reports, figures and result files.

- [PubMedQA](https://aclanthology.org/D19-1259/) by Jin et al. (2019). The upstream repository is [MIT licensed](https://github.com/pubmedqa/pubmedqa/blob/master/LICENSE) (copyright 2019 pubmedqa). The loader retrieves data directly from upstream and verifies its hashes. Abstracts may have separate rights. Review [NLM terms](https://www.nlm.nih.gov/databases/download/terms_and_conditions.html) before reuse.
- PubMed metadata · **Courtesy of the U.S. National Library of Medicine.** This historical snapshot may not reflect the most current or accurate data available from NLM. This independent study does not imply NLM endorsement.
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE) is licensed under Apache 2.0. Follow upstream terms for any redistribution, including applicable license and notice requirements.
- This repository distributes no abstracts, source data files, full answer keys, model weights or adapters. Outputs include PMIDs, sampling order, model predictions, scores, training logs and aggregate statistics.
