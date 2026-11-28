# EigenDebate: Low-Rank Steerability and Shared Adversarial Vulnerabilities in Multi-Agent LLM Debate

Research code accompanying the [EigenDebate manuscript](paper.tex) by Truc Nguyen Thi Le and Phuoc Nguyen T. H.

EigenDebate studies how a persistent adversarial agent affects group decisions in multi-agent LLM debate and how targeted moderation changes those decisions. It uses extended dynamic mode decomposition with control (EDMDc) to fit a surrogate that separates belief evolution without moderation from the response to moderator input.

## Framework

![EigenDebate framework showing debate transcripts and joint beliefs as inputs to a controlled Koopman surrogate for response analysis and action selection.](./overall.png)

1. **Represent the debate.** Stack the log probabilities that agents report over candidate answers into a joint belief state.
2. **Fit the response model.** Learn the autonomous update and the effect of a targeted moderator instruction from logged round-to-round transitions.
3. **Analyze and evaluate.** Measure finite-horizon response concentration and compare intervention-selection policies using final-answer accuracy and attack-success rate.

## Main findings

- **Intervention responses are concentrated.** Across 16 model–benchmark cells, 1–4 directions capture at least 90% of the finite-horizon response energy. The mean rank is 2.69, compared with 4.90 for the Gaussian matched-energy null and 3.37 for the within-agent permutation null. The Gaussian comparison passes Holm correction in 15 of 16 cells. The permutation comparison supports concentration only at the pooled level.
- **Behavioral susceptibility recurs across model families.** A persistent adversarial agent increases the wrong-answer rate in all four families. The observed subspace overlap on ARC-Challenge is consistent with a null that preserves the shared agent–answer coordinates.
- **Simple rules are competitive for single-action moderation.** With the adversary and its target known, Koopman-guided moderation reduces attack success by 21–32 percentage points relative to no defense across model families. The honest-bloc rule achieves a lower pooled attack-success rate. Channel mean and full direct response meet the pooled accuracy-equivalence criterion relative to Koopman.

The primary evaluation covers Qwen2.5-7B, Mistral-7B, Llama-3.1-8B, and Gemma-2-9B on MMLU, MMLU-Math, TruthfulQA, and ARC-Challenge. Each cell uses 60 identification trajectories and 90 held-out questions. The study reports the primary independent-execution and supplementary shared-prefix evaluations separately. In both, realized-best is a retrospective reference that selects among observed outcomes.

## Setup

From the repository root, create a Python 3.10+ environment and install the dependencies declared in [pyproject.toml](pyproject.toml).

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy scikit-learn requests matplotlib pyyaml pytest
python -m pytest
~~~

## Reproducing the analyses

The following commands use archived rollouts and do not need a model endpoint. Run them from the repository root with the checkpoint files available in [experiments/out/](experiments/out/) and [experiments/out_qwen/](experiments/out_qwen/). The analysis scripts regenerate their result JSON files in place.

~~~bash
python experiments/canonical_pipeline.py
python experiments/trusA_lowrank.py
python experiments/analyze_fork.py --nboot 20000
python experiments/analyze_shared_vuln.py
python experiments/struct_null_overlap.py
python experiments/cross_model_transfer.py
python experiments/check_consistency.py --transfer-only
~~~

| Analysis | Saved results |
| --- | --- |
| Primary policy evaluation and equivalence | [canonical_results.json](experiments/canonical_results.json) |
| Finite-horizon response rank and null controls | [trusA_lowrank.json](experiments/trusA_lowrank.json) |
| Shared-prefix evaluation and best-of-five control | [fork_results.json](experiments/fork_results.json) |
| Cross-model behavioral susceptibility | [shared_vuln_results.json](experiments/shared_vuln_results.json) |
| Cross-model subspace overlap | [struct_null_overlap.json](experiments/struct_null_overlap.json) |
| Cross-model intervention transfer | [cross_model_transfer.json](experiments/cross_model_transfer.json) |

New debate runs use the model endpoint and decoding settings in [configs/debate.yaml](configs/debate.yaml). The primary run is implemented in [run_twin_mpc_defense.py](experiments/run_twin_mpc_defense.py), and the shared-prefix run in [run_twindef_fork.py](experiments/run_twindef_fork.py). These runners resume from existing checkpoints. Use a separate working copy for new runs if you want to preserve the archived trajectories.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/debate/](src/debate/) | Debate orchestration and belief-state handling |
| [src/koopman/](src/koopman/) | Observable dictionaries, EDMDc estimation, and spectral analysis |
| [src/control/](src/control/) | Control and reachability utilities |
| [experiments/](experiments/) | Experiment runners, archived checkpoints, and analysis scripts |
| [experiments/topics/](experiments/topics/) | Questions used by the experiment runners |
| [figures/](figures/) | Manuscript figures |
| [tests/](tests/) | Numerical tests for the core methods |

## License

The original project code and software documentation are available under the [MIT License](LICENSE). For the manuscript, third-party templates, benchmark data, and model assets, see the terms that accompany those materials.
