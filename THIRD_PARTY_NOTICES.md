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

## Published algorithms and research

The following are method/design references, not claims of original research
or copied source code:

- Pierre Dellacherie feature family / Tetris controller discussion:
  Thiery and Scherrer, [*Building Controllers for Tetris*](https://hal.science/inria-00418954/).
- The convolutional Atari DQN architecture is based on the published
  [Mnih et al. Nature DQN work](https://doi.org/10.1038/nature14236).
- The value/advantage network decomposition follows the published
  [Dueling Network Architectures paper](https://proceedings.mlr.press/v48/wangf16.html).
- Double DQN follows
  [van Hasselt, Guez, and Silver](https://ojs.aaai.org/index.php/AAAI/article/view/10295).
- DAgger follows
  [Ross, Gordon, and Bagnell](https://proceedings.mlr.press/v15/ross11a.html).
- Additional placement-agent and search design inspiration is linked in
  `README.md`.

## Scope and limits of this review

The review found and documented the exact coefficient and transition-table
matches above, checked source headers and in-repository attributions, and
found no vendored third-party source tree. It was not an exhaustive
whole-internet code-similarity scan and cannot prove that no other code has
ever appeared elsewhere. In particular, the initial repository had no
version history predating its first GitHub commit, so historical authorship
cannot be established from Git alone.
