# NES Tetris RL Lab

An experimental Tetris reinforcement-learning project with two paths: a
legacy pixel/action DQN using `nes-py` / `gym-tetris`, and the active
board-state placement DQN that learns one legal `(rotation, column)` decision
per piece in TetrisGYM before optional NES fine-tuning. The desktop app focuses
on this placement-level workflow.

The repository does **not** contain a ROM. Supply a legally obtained `.nes` file when running the scripts.

## What it does

- The legacy pixel path converts emulator frames to 84x84 grayscale images and stacks four frames for a Nature-DQN convolutional model.
- The active placement path uses board/piece state, a legal-action mask, and Double DQN with target-network updates.
- The heuristic planner supplies an explicit baseline and imitation labels; DAgger adds labels on states visited by the learned policy.
- A headless simulator supports repeatable seeded evaluation before transferring a placement checkpoint to the ROM environment.

## Repository layout

```text
configs/             Runtime configuration and calibrated rotation data
data/calibration/   Calibration measurements
results/legacy/     Previously generated example evaluation CSVs
src/                 Python training, environment, policy, and tooling code
tests/               Unit and regression tests
ui/                  Desktop control panel
```

Generated model checkpoints, large imitation datasets, virtual environments,
and fresh experiment outputs stay local and are excluded from Git.

## Project map

| File | Purpose |
|---|---|
| `src\train.py` | Train a named DQN agent and save metrics/checkpoints. |
| `src\play.py` | Watch an agent or compare named checkpoints. |
| `ui\app.py`, `run_app.bat` | Desktop controls for placement training, imitation, candidate scoring, NES fine-tuning, and evaluation. |
| `src\agent.py`, `src\model.py` | Double-DQN learner and dueling CNN. |
| `src\replay_buffer.py` | Frame replay with reset- and ring-safe frame stacking. |
| `src\wrappers.py` | Emulator compatibility, reward shaping, frame skip, and preprocessing. |
| `src\board_reader.py` | Reads the visible 10x20 board from emulator RAM. |
| `src\placement_search.py` | Pure heuristic tetromino placement search. |
| `src\train_tetrisgym_dqn.py`, `src\train_tetrisgym_imitation.py` | Placement-policy training, validation, and planner distillation. |
| `src\train_tetrisgym_dagger.py` | Iterative planner labeling on states visited by the learned policy. |
| `src\candidate_ranker.py`, `src\train_tetrisgym_candidate.py` | Shared legal-afterstate scorer and iterative planner correction trainer. |
| `src\evaluate_tetrisgym.py` | Paired fixed-seed benchmarks and planner-agreement diagnostics for DQN and candidate scorers. |
| `src\watch_tetrisgym.py`, `src\watch_candidate_nes.py` | Visual watchers for the simulator and NES emulator. |
| `src\generate_imitation_data.py` | Generates planner demonstrations from the wrapped environment. |
| `src\pretrain.py`, `src\pretrain_v2.py` | Behavior-cloning warm start; v2 can render periodic demos. |
| `tests\test_replay_buffer.py` | Focused replay-buffer regression tests. |

## Attribution and code provenance

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for direct data and
coefficient attribution, research citations, external design inspirations,
dependencies, and the limits of the provenance review.

## Setup

Use a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Some `nes-py` / `gym-tetris` package combinations use different environment APIs; `src\wrappers.py` deliberately normalizes both common variants.

Large generated demonstration arrays, virtual environments, checkpoints, and
benchmark output are deliberately excluded from Git. The repository contains
the scripts needed to regenerate them; NES ROMs must be supplied separately
and are never included.

To clone the project:

```powershell
git clone https://github.com/liukaiwei6310/nes-tetris-rl-lab.git
cd nes-tetris-rl-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Verify the replay buffer

```powershell
python -m unittest discover -s tests -t . -p "test_replay_buffer.py"
```

Run this before creating data or beginning a long training run.

## Run the desktop UI

On Windows, double-click `run_app.bat`, or start it once from PowerShell with
`.\.venv\Scripts\python.exe ui\app.py`. The control panel can run standalone
placement-DQN training, planner imitation, candidate-afterstate scoring,
NES fine-tuning, seeded policy benchmarks, and a visual-watch tab for the
planner or learned checkpoints in either TetrisGYM or the NES emulator. For NES,
select **NES emulator**, browse to your legally obtained ROM, and use the
candidate scorer with the calibrated rotation table. It streams progress in
the window and can stop an active run.
Training and evaluation run as child processes, so closing the UI does not
provide a graceful checkpoint guarantee; use **Stop** to terminate the run
after its most recent periodic checkpoint.

The DQN training tab validates on its fixed seed list and writes the strongest
checkpoint to `checkpoints/<run-name>/placement_best.pt`. The benchmark tab
includes random, one-step heuristic, and lookahead-planner baselines whether
or not a learned checkpoint is selected.

To watch the candidate scorer directly in NES Tetris without the desktop UI:

```powershell
python src\watch_candidate_nes.py `
  --rom "C:\path\to\your\legally-obtained\Tetris.nes" `
  --policy candidate `
  --checkpoint artifacts\checkpoints\candidate_ranker_seed17_large.pt `
  --rotation-table configs\rotation_table.json `
  --pieces 100
```

The candidate model was trained and benchmarked in TetrisGYM; NES control is
an unverified transfer test. The watcher reports a placement audit after each
lock, so check the observed NES placements rather than assuming the simulator
score transfers. Rotation calibration is ROM-specific.

## Recommended experiment: planner vs. learned policy

The adaptive lookahead planner is the current performance baseline and can
also serve as the teacher for the placement policy. Treat the planner as the
benchmark, not a learned model as the baseline. Keep training/validation seeds
separate from held-out evaluation seeds. First create an imitation checkpoint
and then evaluate it on a fixed held-out set:

```powershell
python src\train_tetrisgym_imitation.py `
  --steps 20000 `
  --epochs 8 `
  --seed 17 `
  --validation-seed 10000 `
  --validation-steps 5000 `
  --high-stack-weight 0.5 `
  --line-clear-weight 0.5 `
  --out artifacts\checkpoints\planner_bc.pt

python src\evaluate_tetrisgym.py `
  --seeds 211 223 227 229 233 239 241 251 257 263 `
  --checkpoint planner_bc=artifacts\checkpoints\planner_bc.pt `
  --output artifacts\eval\planner_bc.csv
```

The evaluator always includes random-legal, one-step heuristic, and lookahead
planner baselines. It reports paired line-clear wins/ties/losses, mean and
median line differences with a deterministic bootstrap 95% interval, top-out
rate, survival placements, score, final board quality (height, holes,
bumpiness), and policy-decision throughput. Use the same held-out seeds and
environment options for every candidate. A checkpoint only demonstrates an
improvement if it closes the planner gap on held-out seeds; existing small
runs show learned checkpoints currently trail the planner substantially. For
checkpoint runs, the CSV also
records action-level agreement with the planner, split by board height, active
piece, and legal-action count. This distinguishes "same decisions, worse
outcomes" from a policy that is choosing different placements. Each evaluation
CSV has a `.meta.json` sidecar with arguments, runtime versions, and a source
fingerprint so results remain attributable even in a folder without Git
history.

Imitation training uses a separate validation piece stream and saves
`<checkpoint>.diagnostics.json`, including held-out action accuracy split by
board height, current piece, number of legal placements, and whether the
planner's move clears lines. The two optional example weights emphasize
high-stack and line-clearing examples; compare them against zero-weight runs
instead of assuming weighting helps.

The placement DQN trainer accepts `--validation-seeds 17 29 41`. At each
checkpoint interval it evaluates those seeds and saves the best model as
`placement_best.pt`, selecting by average cleared lines and then survival
placements. It also reports wall-clock placements/second and an approximate
split of time in the environment and gradient updates. Keep those validation
seeds out of final reporting. Add
`--reward-mode none` or `--reward-mode tetris` to compare the default
clean-board potential against no board-shape shaping or an added four-line
well-readiness potential. Pass the same reward mode to the evaluator when
comparing a run.

## Learning-system design decisions

The active agent is a legal-placement, board-state Double DQN. Its policy
chooses one `(rotation, column)` for the current piece; the action mask is used
for exploration, greedy choice, and the next-action bootstrap. The online
network selects the next action while the target network evaluates it. Keep
this small, inspectable baseline until it is competitive with the planner.
This follows the useful placement/afterstate pattern found in projects such
as [uvipen's DQN](https://github.com/uvipen/Tetris-deep-Q-learning-pytorch)
and the [Carson Stanton / Sharpless placement-agent comparison](https://github.com/CarsonStantonSharpless/Tetris_RL);
their scores are not treated as directly comparable benchmarks.

Behavior cloning is only the initialization step. The first expert data comes
from planner-controlled board trajectories; DAgger then lets the learned
policy control the board, queries the planner on the states the learner
actually visits, appends those labels, and retrains. This addresses covariate
shift: matching planner actions on planner states alone does not guarantee
stable closed-loop play. Launch it from the **DAgger** tab or run:

```powershell
python src\train_tetrisgym_dagger.py `
  --initial-examples 20000 `
  --rollout-steps 5000 `
  --iterations 3 `
  --validation-games 10 `
  --seed 17 `
  --validation-seed 10000 `
  --out artifacts\checkpoints\planner_dagger.pt
```

Each DAgger round is judged on closed-loop validation games, and the best
validation checkpoint is retained. Keep the UI's Benchmark seeds as a
separate final test set; do not select rounds or tune settings against it.
Compare planner-only, behavior cloning, DAgger, scratch DQN, and
BC-initialized DQN on identical held-out seeds. Repeat training with multiple
training seeds before attributing a gain to a setting.

The board-quality reward is a potential function `Phi(s)`. Its dense shaping
term is `gamma * Phi(s_next) - Phi(s)`, with terminal next-state potential set
to zero; the environment's default shaping discount matches the placement
DQN's `gamma=0.99`. Line-clear and terminal rewards remain task rewards.
During algorithm comparisons, freeze reward mode and all other environment
rules. Run the `clean`, `none`, and `tetris` reward ablations separately,
changing only that one factor.

The trainer reports approximate wall-clock time in environment stepping and
gradient updates; the evaluator reports policy decision throughput. DAgger
diagnostics also separate initial expert collection, learner rollouts,
training, and validation time. This is the evidence to use before attempting
vectorized environments or a native simulator.

Use one controlled iteration loop:

1. Profile environment stepping, planner labeling, model updates, and policy
   decision throughput before considering a native-engine rewrite or parallel
   environment work.
2. Fix the state/action contract, piece preview, reward, and environment
   settings; compare the planner, BC, DAgger, scratch DQN, and BC+DDQN on the
   same held-out seed set. Report lines, lines per placement, survival,
   top-outs, board quality, confidence intervals, and wall-clock cost.
3. Only after DAgger and reward ablations are understood, compare the current
   flattened-state MLP against a compact afterstate-value model that scores
   legal resulting boards plus interpretable features (height, holes,
   transitions, wells, and bumpiness). Keep this as a gated architecture
   experiment, not a simultaneous change to rewards or training data.
4. Treat TetrisGYM-to-NES as a separate transfer test. First audit state,
   rotation, spawn, piece-stream, and action execution parity; compare on NES
   against an NES planner/baseline and report NES metrics separately.

Do not add transformer/AlphaZero/MCTS or prioritized replay yet, do not assume
that more gradient steps fix a weak policy, and do not keep adding reward
terms while changing the policy architecture. First establish whether
remaining error comes from off-distribution states, simulator/action mismatch,
reward objective, or representation. The placement-afterstate and legal-mask
design is supported by examples such as [bogdan-miron's placement-action
framework](https://github.com/bogdan-miron/Tetris-Research-RL-Framework);
search-heavy alternatives such as [Alpha Tetris](https://github.com/jsueling/alpha-tetris)
are deliberately deferred until a profile and baseline justify their cost.

For a simple repeatable reward ablation, train separate names with identical
seeds and settings, changing only the reward mode:

```powershell
python src\train_tetrisgym_dqn.py --agent-name clean_seed7 --seed 7 --steps 100000 --reward-mode clean --validation-seeds 17 29 41
python src\train_tetrisgym_dqn.py --agent-name unshaped_seed7 --seed 7 --steps 100000 --reward-mode none --validation-seeds 17 29 41
python src\train_tetrisgym_dqn.py --agent-name tetris_seed7 --seed 7 --steps 100000 --reward-mode tetris --validation-seeds 17 29 41
```

Generated datasets, evaluation CSVs, and checkpoints belong under `artifacts\`
or `checkpoints\`, not alongside source. These paths are ignored by Git. The
existing large `.npz` files are preserved; do not regenerate them unless a
fresh dataset is actually needed.

## Candidate afterstate scorer

The candidate-scorer tab is a small architecture experiment: a shared network
scores each legal resulting board and placement features, then adds planner
labels from learner-visited states. It selects the best closed-loop validation
checkpoint. Benchmark it through the UI by setting **Checkpoint type** to
**Candidate scorer**, or run:

```powershell
python src\train_tetrisgym_candidate.py `
  --initial-examples 5000 `
  --rollout-steps 2500 `
  --iterations 3 `
  --epochs 6 `
  --validation-games 10 `
  --seed 17 `
  --validation-seed 10000 `
  --out artifacts\checkpoints\candidate_ranker_seed17.pt

python src\evaluate_tetrisgym.py `
  --seeds 211 223 227 229 233 239 241 251 257 263 `
  --candidate-checkpoint candidate=artifacts\checkpoints\candidate_ranker_seed17.pt `
  --output artifacts\eval\candidate_ranker_seed17.csv

python src\watch_tetrisgym.py `
  --policy candidate `
  --checkpoint artifacts\checkpoints\candidate_ranker_seed17.pt `
  --seed 211
```

For longer runs, continue from an existing ranker with `--resume <checkpoint>`,
set a wall-clock budget with `--time-limit-hours <hours>`, and bound retained
training data with `--max-training-examples <count>`. The requested output path
stores the best checkpoint by validation performance; `<output>.latest` stores
the latest iteration separately, and diagnostics are written beside them.

The candidate model began as an experiment; the larger run below is now
approximately at planner parity on held-out simulator seeds. Keep the
lookahead planner as the reference baseline when comparing future models.

The current 12,500-example candidate checkpoint achieved 197.8 average lines
over 500 placements on the ten untouched seeds used for the prior benchmark
(211, 223, 227, 229, 233, 239, 241, 251, 257, 263), with no top-outs and
82.7% planner-action agreement. The lookahead planner averaged 197.9 lines;
the paired mean difference was -0.1 lines (95% bootstrap interval -1.1 to
+0.8). This is near parity with the project's planner on this simulator and
test, not evidence of parity with human players or NES hardware. The CSV and
metadata are in `artifacts\eval\candidate_ranker_seed17_large_heldout.csv`
and its `.meta.json` sidecar.

An additional 7-hour continuation from that checkpoint completed 103
planner-correction iterations, with a 100,000-example rolling training set.
On a separate ten-seed test (62000-62009), the best validation checkpoint
averaged 197.7 lines and 500 placements with no top-outs, versus 198.3 lines
for the lookahead planner; paired mean difference was -0.6 lines (95%
bootstrap interval -1.3 to 0.0), with 84.6% planner-action agreement. This
did not establish a meaningful improvement over the earlier checkpoint. Use
`artifacts\checkpoints\candidate_ranker_overnight_20260928.pt` (the best
checkpoint), not its `.latest` companion, which did worse on the fresh test.
The evaluation is in `artifacts\eval\candidate_ranker_overnight_heldout.csv`.

## Generate fresh imitation data

Existing `imitation_data.npz` files created before the replay-alignment fix should not be reused. Generate a new file:

```powershell
python src\generate_imitation_data.py `
  --rom "C:\path\to\Tetris (USA).nes" `
  --num-frames 200000 `
  --out artifacts\datasets\imitation_data_fixed.npz
```

`src\generate_imitation_data.py` is the legacy no-rotation generator. Use
`src\generate_imitation_data_v2.py` for rotation-aware demonstrations; it uses
`configs\rotation_table.json`, which must be calibrated for the selected ROM.

The rotation-aware planner uses adaptive placement scoring: it favors building
a right-side four-line well while the stack is low, then switches to a
survival-focused score at 12 rows of stack height. Its default placement
evaluator uses the classic Dellacherie feature family (landing height, eroded
piece cells, row/column transitions, holes, and cumulative wells), plus a
penalty for sealed empty pockets, a contact bonus for touching the existing
stack, and a small near-complete-row bonus. Its Tetris strategy also rewards
the exact four-row setup with the rightmost well left empty, inspired by
StackRabbit's board-value and Tetris-readiness evaluation. With a known next
piece, the planner uses bounded lookahead over the observed next piece and
then an expected-value rollout over the classic NES randomizer's empirical
piece-transition probabilities. It considers the four strongest first
placements and two strongest follow-ups, while preserving line-clearing
candidates outside those shortlists. A lightweight board estimate scores
the final stochastic ply, keeping this three-ply search practical in Python.
The NES transition table is adapted from StackRabbit's
`src/server/precompute.ts`; the feature family is
described in Thiery and Scherrer's *Building Controllers for Tetris*
([paper](https://hal.science/inria-00418954/)).

### Placement-level RL

`src\train_placement_dqn.py` is a separate board-state RL path. It chooses one
legal `(rotation, column)` macro-action per piece, uses the RAM-derived board
and piece preview as its state, and trains only after a placement locks.
Variable-length actions use `gamma ** elapsed_decisions` when bootstrapping.
This avoids asking the learner to discover low-level button timing while also
avoiding planner labels: actions are exploratory and get their value from
environment reward. It requires the ROM-specific calibrated rotation table.
The trainer checks the emulator-reported orientation after rotation inputs,
does not spend extra idle frames after a piece spawns, and treats a board with
no legal placement as a terminal top-out.

```powershell
python src\train_placement_dqn.py `
  --agent-name placement_trial `
  --rom "C:\path\to\Tetris (USA).nes" `
  --rotation-table configs\rotation_table.json `
  --steps 50000
```

The legacy `src\train.py` pixel-based DQN remains available; its checkpoints are
not compatible with this placement-action model.

### Standalone TetrisGYM mode

If you do not want to use the NES ROM, `src\tetrisgym_env.py` provides a
TetrisGYM-style placement environment. It uses the same RAM-free board state
and masked `(rotation, column)` actions, but applies placements directly to a
NumPy board. Train it with:

```powershell
python src\train_tetrisgym_dqn.py `
  --agent-name tetrisgym_run1 `
  --steps 50000
```

This checkpoint is separate from both the pixel DQN and the NES placement DQN.
It does not require `--rom` or `configs\rotation_table.json`.
Its reward includes line-clear credit and board-quality potential shaping
based on height, holes, bumpiness, and closed pockets.

An optional seeded elevation curriculum samples deterministic piece-stream
seeds and accepts a scenario only when a legal three-placement sequence keeps
the board's maximum column height at or below a configured limit. Seed search
is bounded (128 attempts by default) and raises an error rather than silently
returning a scenario that violates the requested constraint.

With the curriculum enabled, reward shaping gives the planner's ideal
three-piece placement a positive bonus, gives other chosen placements a
negative planner bonus, and penalizes each row above the elevation limit. The
planner checks every current placement, then uses a bounded lookahead beam
(width 3 by default) over the two previews; the DQN receives both previews
along with the current piece. Actions remain legal-placement choices and the
environment's normal terminal behavior is unchanged. For example:

```powershell
python src\train_tetrisgym_dqn.py `
  --agent-name low_stack_curriculum `
  --steps 50000 `
  --seed 17 `
  --elevation-limit 8 `
  --elevation-seed-attempts 128 `
  --ideal-reward-weight 0.5 `
  --elevation-penalty 1.0 `
  --elevation-lookahead-width 3
```

Evaluate under the same seed-generation and reward settings with
`src\evaluate_tetrisgym.py --elevation-limit 8 --elevation-seed-attempts 128
--ideal-reward-weight 0.5 --elevation-penalty 1.0 --elevation-lookahead-width
3`. Its CSV includes both the requested reset seed and the accepted scenario
seed/piece triplet for reproduction.

### Three-piece full-clear puzzle training

For line-clear learning, use `--three-piece-clear`. Each episode is a new
seeded puzzle: the generator lays out eight starter blocks in the bottom two
rows (initial height at most 2), samples exactly three pieces, and accepts the
scenario only when a simulated legal sequence clears both rows and leaves the
entire board empty. The DQN sees the initial current piece and both previews;
no fourth piece is introduced during the three-placement episode. Its reward
strongly favors the verified solution actions, each cleared line, and the
complete board clear. Training reports the rolling 20-episode full-clear
rate. This directly trains line clearing instead of rewarding survival or
taller stacks. Puzzle mode also defaults to a faster 5,000-step epsilon
decay, which is appropriate for the short trials (override it with
`--epsilon-decay-steps`). By default, verified solution actions guide 50% of
early exploration and linearly fade out over 5,000 steps; tune these with
`--puzzle-expert-probability` and `--puzzle-expert-decay-steps`:

```powershell
python src\train_tetrisgym_dqn.py `
  --agent-name three_piece_clear `
  --steps 50000 `
  --seed 17 `
  --three-piece-clear
```

The random generator checks up to 256 reproducible scenario seeds per reset
(configurable with `--puzzle-seed-attempts`) and never starts an unsolvable
puzzle. Compare policies on reproducible puzzle trials and report full-clear
rates with:

```powershell
python src\evaluate_tetrisgym.py `
  --three-piece-clear `
  --seeds 0 1 2 3 4 5 6 7 8 9 `
  --checkpoint three_piece=checkpoints\three_piece_clear\placement_final.pt
```

To watch the agent and hot-reload checkpoints while it learns:

```powershell
python src\watch_tetrisgym.py `
  --policy dqn `
  --watch-checkpoint-dir checkpoints\three_piece_clear `
  --episodes 0 `
  --seed 17 `
  --three-piece-clear
```

### Shared placement model for Gym and NES

The Gym and NES placement trainers share the same state encoding
(200 board cells, current piece, two preview pieces, and line count), action
encoding, legal-action masking, and Q-network architecture. A checkpoint can
therefore be transferred between them. This is not the pixel-DQN model.
Older two-preview placement checkpoints can still be loaded; the new third
preview inputs start at zero so the old policy behavior is retained initially.

Recommended workflow:

```powershell
# Pretrain a common placement policy without the ROM
python src\train_tetrisgym_dqn.py `
  --agent-name shared_pretrain `
  --steps 100000

# Fine-tune that same policy on the real NES environment
python src\train_placement_dqn.py `
  --agent-name shared_nes `
  --rom "C:\path\to\Tetris (USA).nes" `
  --rotation-table configs\rotation_table.json `
  --init-checkpoint checkpoints\shared_pretrain\placement_final.pt `
  --steps 50000
```

The resulting `shared_nes` checkpoint is the NES-adapted model. The
`shared_pretrain` checkpoint remains usable with TetrisGYM. Because NES and
TetrisGYM have different piece randomizers, timing, and reward dynamics,
fine-tuning on NES is necessary for reliable NES play; a single checkpoint
cannot be expected to be optimal in both domains without alternating training.

Watch a trained checkpoint:

```powershell
python src\watch_tetrisgym.py `
  --checkpoint checkpoints\tetrisgym_run1\placement_final.pt `
  --episodes 3
```

To watch a training run live, open a second terminal while training is active.
The viewer follows and reloads each new numbered checkpoint as it is saved;
it keeps playing continuously, shows the current DQN action/reward and the
three-piece preview, and draws the elevation limit when enabled:

```powershell
python src\watch_tetrisgym.py `
  --policy dqn `
  --watch-checkpoint-dir checkpoints\low_stack_curriculum `
  --episodes 0 `
  --seed 17 `
  --elevation-limit 8
```

Set `--checkpoint-poll-steps` to change how frequently it checks for an
updated checkpoint (default 25 placements). Press Ctrl+C in the viewer
terminal or close its Matplotlib window to stop watching; this does not stop
the training process.

Compare policies on repeatable piece sequences (defaults to seeds `0` through
`9`), including random-legal and heuristic baselines:

```powershell
python src\evaluate_tetrisgym.py `
  --seeds 10 20 30 40 50 `
  --checkpoint gym_run1=checkpoints\tetrisgym_run1\placement_final.pt `
  --checkpoint shared=checkpoints\shared_pretrain\placement_final.pt
```

This writes per-seed results to `tetrisgym_seeded_eval.csv`.

Pass `strategy_mode="balanced"`, `"tetris"`, or `"survival"` to
`placement_search.best_placement` to select a fixed strategy; `"adaptive"` is
the default. To train from demonstrations generated by the updated planner,
create a fresh dataset rather than reusing older planner data:

```powershell
python src\generate_imitation_data_v2.py `
  --rom "C:\path\to\Tetris (USA).nes" `
  --rotation-table configs\rotation_table.json `
  --num-frames 200000 `
  --out artifacts\datasets\imitation_dellacherie.npz

python src\pretrain_v2.py `
  --data artifacts\datasets\imitation_dellacherie.npz `
  --out artifacts\checkpoints\imitation_dellacherie.pt `
  --steps 20000
```

## Pretrain, then fine-tune

For the placement-level model, first imitate the strong board-state planner in
the standalone TetrisGYM environment, then fine-tune with Double DQN:

```powershell
python src\train_tetrisgym_imitation.py `
  --steps 20000 `
  --epochs 8 `
  --out checkpoints\tetrisgym_imitation\placement_final.pt

python src\train_tetrisgym_dqn.py `
  --agent-name tetrisgym_imitation_finetune `
  --steps 100000 `
  --init-checkpoint checkpoints\tetrisgym_imitation\placement_final.pt
```

The imitation stage uses the same state encoding, 40 placement actions, and
legal-action masks as both Gym and NES. Its checkpoint can therefore also be
used to initialize `src\train_placement_dqn.py` for NES fine-tuning.

```powershell
python src\pretrain_v2.py `
  --data artifacts\datasets\imitation_dellacherie.npz `
  --out artifacts\checkpoints\imitation_dellacherie.pt `
  --steps 20000

python src\train.py `
  --agent-name imitation_dellacherie_finetune `
  --rom "C:\path\to\Tetris (USA).nes" `
  --init-checkpoint checkpoints\imitation_dellacherie.pt `
  --steps 2000000
```

Each Gym placement-DQN run writes `run_config.json`, per-episode `episodes.csv`,
`run_summary.json`, and periodic/final/best checkpoints to
`checkpoints/<agent-name>/`. Use a new name for a new experiment; reusing a name
overwrites its run metadata and can replace checkpoints. NES placement runs
also record timestamped arguments and the source fingerprint in `config.json`.

The active research path is placement-level training in TetrisGYM, followed by
seeded planner comparison and (when desired) NES fine-tuning. The pixel DQN,
older NES imitation-data generators, and their pretraining scripts remain
available for legacy experiments; they are not used by the desktop UI's
standalone planner-imitation workflow.

### Strategy bias

Training defaults to `--strategy-mode clean`, a dense reward difference that
rewards reducing holes, height, and surface bumpiness. This supplies useful
feedback between line clears without choosing actions for the network.

For an experimental four-line-clear preference, use `--strategy-mode tetris`.
It additionally rewards a capped four-cell well on the right edge, suitable
for a vertical I piece, while penalizing wells deeper than four cells. Start
with a separate agent name and compare it against `clean`:

```powershell
python src\train.py --agent-name tetris_bias_1 --rom "C:\path\to\Tetris (USA).nes" --strategy-mode tetris --steps 2000000
```

Set `--strategy-mode none` or `--strategy-bias 0` for an unshaped baseline.

## Playback

The default NES watcher now runs the board-state lookahead planner, which
substantially outperformed the learned checkpoints in seeded evaluation. To
watch it play:

```powershell
python src\watch_placement_nes.py `
  --rom "C:\path\to\Tetris (USA).nes"
```

To watch a learned placement-DQN checkpoint instead, pass
`--policy dqn --checkpoint checkpoints\placement_run3\placement_final.pt`.
This is distinct from the original pixel/action DQN used by `src\play.py`. Close
the game window or press Ctrl+C in the terminal to stop.

Likewise, `src\watch_tetrisgym.py` defaults to the planner; use
`--policy dqn --checkpoint <path>` to watch a learned Gym checkpoint. The
seeded evaluator includes both the one-step heuristic and full lookahead
planner so improvements can be compared reproducibly.

Named-agent playback defaults to the newest numbered checkpoint, avoiding an older `dqn_final.pt` from a previous interrupted or reused run:

```powershell
python src\play.py --agent-name real_run_2 --rom "C:\path\to\Tetris (USA).nes"
```

Use `--which final` only when you specifically want `dqn_final.pt`.

## Live game window

Use the dedicated watcher to open a visual game window. With no agent name it
selects the newest registered agent and its newest numbered checkpoint:

```powershell
python src\watch.py --rom "C:\path\to\Tetris (USA).nes"
```

To watch a specific model instead:

```powershell
python src\watch.py --agent-name real_run_2 --rom "C:\path\to\Tetris (USA).nes" --episodes 10
```

Press `Ctrl+C` in the terminal to stop the viewer.
