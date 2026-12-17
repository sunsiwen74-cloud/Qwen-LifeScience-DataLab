# Scientific Evidence Organization, Parameter-Efficient Fine-Tuning and Data Effectiveness in Qwen for Life Sciences

## Research question and estimand

Does moving reported results earlier in the training context improve test macro-F1 under a fixed evidence budget? The primary estimate is macro-F1(C) minus macro-F1(B). Comparisons with the base model are descriptive. No improvement is assumed.

## Design

Use 450 expert-labelled training records, 50 stratified validation records and the 500 official test IDs. B reads original sections. C moves explicit results sections first, preserving their internal order and then filling remaining capacity from other sections. Each section is separately tokenized with a newline before concatenation. Keep the first 256 tokens or all available tokens if shorter. The question and chat template are identical. Evaluation always uses original order. Each supervised target is a single decision token. No long answer or prior prediction enters the prompt.

Of 450 pairs, 297 gain result tokens, 128 change sequence with equal result count and 25 remain unchanged. Total evidence length is identical at 108,672 tokens per arm. Result token counts are 35,350 and 61,554. These are heading-based measures, not expert evidence sufficiency ratings.

A uses the untouched checkpoint. B and C independently start from the same checkpoint with identical adapter initialization seed and example order. Optimizer settings are in configs/train.json and scripts/train.py. The training objective scores the correct token against the entire vocabulary. Prediction takes the argmax over three tokens. The validation loss is monitored without selecting a checkpoint. The analysis uses the final step only.

## Interpretation limits

The intervention combines order, truncation and possible removal of study methods. A treatment effect, its comparator and a study population can appear in different sections. An isolated numerical finding may be misleading. Keyword-based diagnostic, prognostic and intervention groups are exploratory. Error review should distinguish missing context, direction reversal, endpoint confusion and unwarranted certainty. Class predictions alone cannot identify internal reasoning. The paired interval estimates test-sampling variability conditional on a single seed. Pretraining overlap and external validity remain unknown.

## Observed results · one run on Tesla T4

The four-example smoke test completed one optimizer update per adapter and checked four validation predictions per arm. The main run used 131,922 prompt tokens per arm for B and C, 540,672 trainable parameters each and 45 optimizer steps each. Fit time including validation was 146.09 s for B and 145.85 s for C. Peak allocated memory was 3,998 MiB or less. Runtime metadata records the requested autocast dtype, not native hardware throughput. Final validation losses were 0.7724 and 0.7362 from 4.5717. The original run did not save adapters.

![Measured test scores and losses](results/full/comparison.png)

| Arm | Accuracy | Macro-F1 | Yes recall | No recall | Maybe recall |
|---|---:|---:|---:|---:|---:|
| A |11.0%|0.0661|0/276|0/169|55/55|
| B |62.8%|0.4245|223/276|91/169|0/55|
| C |61.8%|0.4107|230/276|79/169|0/55|

The base model chose maybe on all 500 questions under this prompt and scoring rule. Both adapters stopped predicting maybe entirely. A constant yes rule gives 55.2% accuracy. Gains over A therefore mix task calibration and evidence use. This run cannot isolate improvements in reasoning. These observations motivated the follow-up below.

C gained 7 correct yes answers in aggregate and lost 12 correct no answers. Of 500 paired decisions, 297 were correct in both, 174 wrong in both, 17 correct only in B and 12 only in C. The C minus B accuracy difference was −1.0 percentage point (paired percentile 95% CI −3.0 to +1.0). Macro-F1 changed by −0.01381 (−0.03024 to +0.00202). Neither estimate establishes a benefit or equivalence. More result tokens and lower final validation loss did not yield a higher observed test score.

| Keyword group | N | A accuracy | B | C |
|---|---:|---:|---:|---:|
| Diagnosis |19|15.8%|52.6%|52.6%|
| Prognosis |85|8.2%|72.9%|71.8%|
| Intervention |50|14.0%|58.0%|66.0%|
| Other |346|11.0%|61.6%|59.2%|

Groups are small or heterogeneous. The intervention difference is four questions and is exploratory.

## Selected error review

All three examples fit within the original 256-token evidence budget. These are post hoc observations about the supplied evidence and reference labels. They cannot identify the model's internal cause of error.

- [PMID 11570976](https://pubmed.ncbi.nlm.nih.gov/11570976/) · Both adapters chose yes against maybe. The case describes inflammatory findings alongside a drug reaction. A categorical disease attribution exceeds what the supplied text resolves.
- [PMID 10375486](https://pubmed.ncbi.nlm.nih.gov/10375486/) · B matched no, C chose yes. Utilization varied with service location, while reported correlations with proxies for population need were weak. Variation alone does not answer what explains it.
- [PMID 23359100](https://pubmed.ncbi.nlm.nih.gov/23359100/) · C matched yes, B chose no. The descriptive postoperative outcome distribution is consistent with the authors' favorable assessment. Matching the label is distinct from establishing a causal treatment effect.

[Metrics](results/full/metrics.json) · [Runtime](results/full/runtime.json) · [Token audit](results/token_audit.json)

## Post hoc exploration after inspecting A/B/C

**Qwen生命科学大模型的科学证据组织、轻量化微调与数据有效性研究**

These analyses were motivated by the observed label collapse. They reuse the original test cases and have no preregistered confirmation claim. All changed instructions and answer token sets were confined to 50 validation examples. The test prompt and lowercase candidate set stayed fixed.

- Compare the original instruction with reversed option order, explicit class definitions and a mapped A/B/C instruction. For each non-letter instruction, reuse the same logits for lowercase, title-case and leading-space lowercase candidates. Record unconstrained first-token argmax and candidate log probabilities. Argmax ties favor the first candidate. Letter mapping changes both instruction and candidate set. No prompt is selected by test score.
- A is frozen. B and C are retrained because the historical adapters were not saved. D uses B's original order with 150 training presentations per class. Each of the 50 maybe records appears three times. Sample 150 distinct yes and 150 distinct no records without replacement. Select the closest total prompt length among 128 seeded draws using only training lengths. This preserves 450 presentations, optimizer, rank, seed, batch and 45 updates. D has 350 unique papers. Changes in diversity, repetition, ordering and topic mix confound the ratio effect.
- Each model receives original-order evidence or the identical question and template with an empty abstract body. This paired test removes evidence at inference only. No question-only training occurs. An empty abstract can be out of distribution and the instruction still refers to evidence. Accuracy differences and changed predictions measure input sensitivity. Neither demonstrates faithful evidence use or scientific reasoning.
- For throughput the exploratory evaluation batch is 8 versus 2 originally. Training microbatch remains 2. Each row uses left padding. Exploratory A's recorded evaluation time includes validation probes. Timing of question-only inference is excluded from the evidence evaluation timer. The actual.json prompt budget describes B. Per-arm budgets are stored in sampling.json.
- Confusion matrices use reference rows and prediction columns ordered yes, no, maybe. Undefined precision or recall is assigned zero. Bootstrap intervals are descriptive and conditional on this run. No multiplicity correction or independent replication is implied. This study covers text evidence organization and single-source class resampling only.

### Findings

**Prompt and token diagnosis.** For the original validation instruction, unrestricted top tokens were lowercase maybe in 48 cases and title-case Maybe in two. All 50 selected maybe under lowercase constrained scoring, with no ties. Lowercase yes/no/maybe map to distinct single tokens 9693/2152/36760. Restricting to title case or space-prefixed candidates still gave 50 uncertain decisions. The latter candidates together had only 0.26% mean probability mass. Explicit definitions alone also left all 50 lowercase decisions uncertain.

Reversing the listed options while retaining lowercase scoring gave 39 yes, 11 no and zero maybe, with five maximum-score ties resolved by candidate order. Title case under this reversed prompt produced 17 yes and 33 no with no ties. Letter mapping produced 10/19/21. This implicates prompt order and verbalization sensitivity. The original collapse was already visible in the unrestricted first token. No single mechanism, general model deficiency or optimal prompting strategy follows from 50 examples. Alternative prompts were never applied to test.

**Reproducibility.** The exploratory run used a Tesla T4. Original versus rerun test predictions agreed on A 500/500, B 496/500 and C 495/500. Rerun C reached 62.0% versus 61.8% originally. Evaluation batch size changed and numerical variability is possible. The cause of each discrepancy is unverified. All following comparisons pair predictions from the same exploratory run.

**Balance.** B and C each used 131,922 prompt tokens, D used 131,920. Each adapter trained for 45 steps with 540,672 trainable parameters. Training including validation took 137.44, 137.22 and 137.54 seconds respectively. D predicted maybe 47 times but only three matched, yielding 6.38% precision, 5.45% recall and 5.88% F1 for maybe. D correctly classified 170 yes, 107 no and 3 maybe cases versus B's 223, 91 and 0. D−B accuracy was −6.8 percentage points (95% CI −10.2 to −3.6), while macro-F1 changed by +0.0017 (−0.0288 to +0.0348). Repetition restored occasional uncertain predictions without clear macro-F1 benefit.

**Evidence removal.** Evidence increased accuracy by 0, 13.6, 6.6 and 11.0 percentage points for A/B/C/D. It changed 0, 213, 151 and 221 decisions. Even D had only three correct uncertain cases with evidence versus four without. The aggregate benefit does not extend uniformly to each class. The always-yes baseline scored 276/500 (55.2%, macro-F1 0.2371). These are classification outcomes under forced choices. No chain of reasoning was assessed.

[Full matrices and precision, recall and F1](results/diagnostics.md) · [Archived validation scores](results/explore/probe.json) · [D sampling](results/explore/sampling.json) · [Runtime](results/explore/runtime.json)
