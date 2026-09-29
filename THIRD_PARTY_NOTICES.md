# Third-party notices and code provenance

This file records external material identified in the project during an
attribution review. The project combines pre-existing files with code added
in response to project requests; the available Git history begins after the
pre-existing files were already present, so it cannot establish the author of
every historical line.

## Dellacherie / El-Tetris heuristic coefficients

`src/placement_search.py` uses six coefficients that match, to the precision
stored here, the coefficients in the `pierre_dellacherie` scoring expression
in [`yanyongyu/python-tetris`, `pytetris/ai.py`](https://github.com/yanyongyu/python-tetris/blob/22644905bc9e94252710b85fc290950fc0c984ec/pytetris/ai.py).
That repository identifies its [MIT license](https://github.com/yanyongyu/python-tetris/blob/22644905bc9e94252710b85fc290950fc0c984ec/LICENSE)
and credits CodeCreator, Copyright (c) 2020. This project uses the
coefficient values with its own
board representation, feature calculations, extra features, strategy modes,
and lookahead code. This notice makes the coefficient provenance explicit;
the review identified the coefficient match, not a wholesale copy of that
upstream module.

The MIT license text from that repository is reproduced below:

```text
MIT License

Copyright (c) 2020 CodeCreator

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NES Tetris piece-transition data

The empirical transition-count table in `src/placement_search.py` matches
the lookup table in
[`GregoryCannon/StackRabbit`, `src/server/precompute.ts`](https://github.com/GregoryCannon/StackRabbit/blob/master/src/server/precompute.ts).
StackRabbit's source comment says the lookup data was provided by Adrien Wu
and HydrantDude. This project uses the published counts as data and expresses
them in a Python mapping; it does not copy StackRabbit's search implementation.
The upstream repository did not expose a `LICENSE` file at the time of this
review, so this notice does not assert a license grant for upstream code.

## Research and project design references

These sources informed algorithm choices, feature families, or comparisons.
They are references and design inspiration, not claims that their research
originated here. This review did not identify copied implementation code from
these sources.

| Source | Use in this project |
| --- | --- |
| Thiery and Scherrer, [*Building Controllers for Tetris*](https://hal.science/inria-00418954/) | Published background for the Dellacherie-style board-feature family used by the planner. |
| Mnih et al., [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236) | Reference for the Nature-DQN convolutional architecture in the legacy pixel agent. |
| Wang et al., [Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.html) | Reference for separating the value and advantage heads in the legacy network. |
| van Hasselt, Guez, and Silver, [Deep Reinforcement Learning with Double Q-learning](https://ojs.aaai.org/index.php/AAAI/article/view/10295) | Reference for the Double-DQN target calculation. |
| Ross, Gordon, and Bagnell, [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html) | Reference for the DAgger training procedure. |
| [uvipen/Tetris-deep-Q-learning-pytorch](https://github.com/uvipen/Tetris-deep-Q-learning-pytorch) | Placement/afterstate-style Tetris agent as an implementation-design example; no source code reuse was identified. |
| [CarsonStantonSharpless/Tetris_RL](https://github.com/CarsonStantonSharpless/Tetris_RL) | Placement-agent comparison as design/benchmarking context; its results are not treated as directly comparable. |
| [bogdan-miron/Tetris-Research-RL-Framework](https://github.com/bogdan-miron/Tetris-Research-RL-Framework) | Legal placement-action framework as a design example; no source code reuse was identified. |
| [jsueling/alpha-tetris](https://github.com/jsueling/alpha-tetris) | Search-heavy alternative considered during design; it is explicitly deferred, not a project implementation source. |
| [GregoryCannon/StackRabbit](https://github.com/GregoryCannon/StackRabbit) | Besides the empirical data described above, its board-value/Tetris-readiness approach inspired the planner's separate four-line-well readiness idea. No StackRabbit search implementation was identified in this project. |

The `nes-py`, `gym-tetris`, `gymnasium`, PyTorch, NumPy, OpenCV, and
Matplotlib packages are external dependencies listed in `requirements.txt`;
the project uses their installed APIs rather than vendoring their source.

## Scope and limits of this review

The review found and documented the exact coefficient and transition-table
matches above, checked the cited design sources and in-repository
attributions, and found no vendored third-party source tree. A code comment in
`src/generate_imitation_data.py` also records that its data-collection logic
evolved from this project's earlier `watch_planner_play.py` v7 tool; those
are project-local files, not an external source. This was not an exhaustive
whole-internet code-similarity scan and cannot prove that no other code has
ever appeared elsewhere. In particular, the initial repository had no
version history predating its first GitHub commit, so historical authorship
cannot be established from Git alone.
