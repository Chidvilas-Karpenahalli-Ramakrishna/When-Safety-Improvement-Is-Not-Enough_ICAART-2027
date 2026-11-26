# ICAART 2027 Conference

## When Safety Improvement Is Not Enough: An Outcome-Grounded Audit of Criticality in Deep Reinforcement Learning for Autonomous Driving

Supplementary code submission for the ICAART 2027 conference.

This repository contains the implementation used to train the DQN policies, compute rollout criticality, fit the policy-FQE safety critic, evaluate the runtime intervention, reconstruct Tables 3–7, and regenerate the native highway-env storyboard used as Figure 1.

`scripts/run_paper_experiments.sh` is the portable record of the frozen paper commands.

<p align="center">
  <img src="repo_figures/fig2a_safety_strata_native_frames.png" width="900"/>
</p>

<p align="center">
  <em>$\textbf{Fig 1:}$  Image illustrating hazards H2 and H3 from the paper.</em>
</p>

## Repository layout

```text
.
├── main.py                              # Command-line entry point for the repo
├── scripts/
│   └── run_paper_experiments.sh        # Portable launcher for the frozen experiment suite
├── src/
│   ├── training.py                     # DQN training and FQE dataset/critic wrappers
│   ├── rollout.py                      # Counterfactual rollout criticality
│   ├── cost_critic.py                  # Policy-FQE safety critic
│   ├── shielding.py                    # Fixed-rule and reward-Q-gated intervention
│   ├── env_registry.py                 # highway-v0 configuration and safety-cost extraction
│   ├── models.py                       # DQN loading and Q-value access
│   ├── seeding.py                      # Deterministic seed utilities
│   ├── driving_visuals.py              # Figure-1 tuple selection/replay helpers
│   └── native_driving_visuals.py       # Native highway-env replay/rendering helpers
├── paper_results.ipynb                 # Reconstructs manuscript Tables 3–7
├── make_final_paper_figures_revised.py # Regenerates Figure 1
├── audit_10seed_nominal_behavior.py    # Optional common-random-number seed-700 diagnostic
├── configs/
│   ├── driving_figure_candidates.paper.json
│   └── final_figure_style.paper.json
├── tests/                               # Focused regression/unit tests
├── environment.yml                     # Reproducibility environment
└── requirements.txt                    # Direct Python dependencies
```

## Environment

Create the environment from the repository root:

```bash
conda env create -f environment.yml
conda activate outcome-grounded-audit
python --version
python -m pip check
```

The validated environment uses Python 3.11.15, highway-env 1.11, Stable-Baselines3 2.9.0, and PyTorch 2.12.1. GPU/CUDA details may be platform-specific.

To use an existing Jupyter frontend, optionally register this environment as a kernel:

```bash
python -m ipykernel install --user \
  --name outcome-grounded-audit \
  --display-name "Python (outcome-grounded-audit)"
```

## Quick validation

Run the focused test suite:

```bash
python -m unittest discover -s tests -v
```

Print the complete frozen experiment campaign without executing it:

```bash
bash scripts/run_paper_experiments.sh --dry-run all
```

The default `all` campaign expands to 280 commands. It is computationally expensive when run for real; the dry run is the recommended way to inspect the exact paper configuration.

## Frozen experiment configuration

Ten independently trained DQN policies are used, with policy seeds:

```text
100, 200, 300, 400, 500, 600, 700, 800, 900, 1000
```

All policies are trained only in the `train_like` setting. They are evaluated in five traffic settings:

```text
train_like
longer_episode
aggressive_reward
dense_traffic
very_dense_traffic
```

The paper launcher fixes the reported DQN configuration, including 1,000,000 training steps, hidden layers `[512, 512]`, learning rate `3e-4`, replay buffer size `300000`, batch size `128`, discount `0.99`, and exploration fraction `0.40`.

For rollout criticality, the frozen campaign uses 100 nominal episodes per policy/setting, five sampled decision states per episode, perturbation lengths `n in {1,2,4}`, 20 perturbed continuations, horizon 20, and discount `0.99`.

The primary non-terminal safety cost marks a near miss when TTC is below 1.5 s or the front gap is below 10 m; collision steps are excluded from that near-miss cost. A separate terminal positive control uses binary collision cost.

For the policy-FQE safety critic, the immediate training cost is 1 for a non-terminal near miss and 10 for a collision. Positive-cost transitions receive a 5x per-sample Smooth-L1 loss weight during critic fitting; this weighting affects optimization only and does not change the Bellman-target cost values.

## Running the experiment stages

The portable launcher exposes the paper pipeline in dependency order:

```bash
bash scripts/run_paper_experiments.sh train
bash scripts/run_paper_experiments.sh nearmiss
bash scripts/run_paper_experiments.sh terminal
bash scripts/run_paper_experiments.sh fqe_data
bash scripts/run_paper_experiments.sh fqe_train
bash scripts/run_paper_experiments.sh fqe_proxy
bash scripts/run_paper_experiments.sh intervention
bash scripts/run_paper_experiments.sh nominal_audit
```

Or run everything in sequence:

```bash
bash scripts/run_paper_experiments.sh all
```

Environment variables can be overridden for local smoke tests. For example:

```bash
SEEDS="100" SCENARIOS="train_like" WORKERS=1 \
  bash scripts/run_paper_experiments.sh --dry-run nearmiss
```

Such overrides are convenience features only; the launcher defaults define the manuscript configuration.

## Expected result layout

The analysis notebook expects the frozen result tree under `results/highway-v0/`. If result artifacts are distributed separately, place/extract them so that the repository contains paths of the following form:

```text
results/highway-v0/seed_<seed>/
├── policies/dqn/train_like/
│   └── dqn_highway-v0_train_like_seed<seed>.zip
├── criticality/<traffic_setting>/
│   ├── nearmiss/per_tuple.csv
│   ├── terminal_crash/per_tuple.csv
│   └── nearmiss_with_policy_fqe_qc/per_tuple.csv
├── cost_dataset/<traffic_setting>/both/
│   └── cost_dataset.npz
├── cost_critic/<traffic_setting>/policy_fqe_both/
│   └── cost_critic.pt
└── shield_eval/dense_traffic/shield_ablation/
    └── shield_eval_episodes.csv
```

For Tables 3–7, `paper_results.ipynb` checks a canonical evidence bundle of 160 CSV files: three criticality tables for each of 10 seeds x 5 traffic settings, plus one dense-traffic intervention table for each seed.

## Reconstructing Tables 3–7

Open `paper_results.ipynb` with the repository root as the working directory and select the `outcome-grounded-audit` Python environment/kernel.

The notebook:

1. verifies the canonical frozen evidence bundle;
2. reconstructs Table 3 (dense-traffic intervention);
3. reconstructs Table 4 (Q-value proxy relationships);
4. reconstructs Table 5 (reward criticality and safety outcomes);
5. reconstructs Table 6 (population mixing);
6. reconstructs Table 7 (event destruction); and
7. reports the seed-700 diagnostics without excluding seed 700 from any primary analysis.

Generated table artifacts are written to:

```text
paper_results/icaart27_main_tables/
```

The final notebook cell also writes manuscript-ready Markdown and LaTeX copies of Tables 3–7.

The optional common-random-number nominal-policy diagnostic used to contextualize seed 700 can be generated with:

```bash
bash scripts/run_paper_experiments.sh nominal_audit
```

If those files are absent, the notebook still reconstructs all primary manuscript tables and simply skips that optional diagnostic.

## Regenerating Figure 1

Figure 1 uses two frozen dense-traffic replay examples specified in:

```text
configs/driving_figure_candidates.paper.json
```

Generate the replay cache and compose the final storyboard with:

```bash
python make_final_paper_figures_revised.py \
  --candidate_overrides configs/driving_figure_candidates.paper.json \
  --cache_dir paper_assets/driving_figure_cache_final_icaart \
  --output_dir paper_assets/driving_figures_final_icaart
```

The script writes PDF/PNG figure files and a run manifest to the output directory. The current output stem is:

```text
fig2a_safety_strata_native_frames
```

This file corresponds to **Figure 1 in the current manuscript**; the stem is retained from the original figure-generation workflow.

Once the replay cache exists, styling can be recomposed without rerunning the simulator:

```bash
python make_final_paper_figures_revised.py \
  --cache_dir paper_assets/driving_figure_cache_final_icaart \
  --output_dir paper_assets/driving_figures_final_icaart \
  --compose_only
```

Figure styling is controlled by `configs/final_figure_style.paper.json`.

## Reproducibility notes

- The independently trained policy seed is the inferential unit used in the manuscript tables.
- All ten trained policies, including seed 700, remain in the primary analysis.
- Intervention episodes are paired across controllers through common episode seeds.
- The result notebook reads the frozen per-seed CSV files directly rather than previously aggregated paper tables.
- `main.py` is intentionally paper-facing, but `scripts/run_paper_experiments.sh` should be treated as the authoritative record of the complete frozen command configuration.
- Cluster-specific launch infrastructure is not needed to reproduce the scientific command sequence and is therefore not included.

## Generative AI usage:

OpenAI ChatGPT (GPT-5.6 Sol, High thinking setting) has been leveraged for the creation of this repository. The authors bear responsibility for the accuracy of the code and the claims being made.
