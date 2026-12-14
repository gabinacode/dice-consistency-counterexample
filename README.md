# When Multi-Label Logistic Loss Fails for Dice

**Gabin Bruniaux** · Independent research manuscript · Unpublished

[Read the paper](output/pdf/bruniaux-dice.pdf) · [LaTeX source](main.tex) · [Exact arithmetic checks](anc/verify.py)

Can a model minimise its training loss exactly and still choose the wrong segmentation mask? For two weighted multi-label logistic losses, two pixels suffice to show how this happens.

## A counterexample you can check by hand

The first pixel always belongs to the mask. The second belongs with probability 4/9. There is only one possible input, so each prediction has a single expected Dice score.

| Prediction | True mask 10 (probability 5/9) | True mask 11 (probability 4/9) | Expected Dice |
|:---|---:|---:|---:|
| 00 | 0 | 0 | 0 |
| 01 | 0 | 2/3 | 8/27 |
| **10** | 1 | 2/3 | **23/27** |
| 11 | 2/3 | 1 | 22/27 |

The optimal mask is **10**. To decide whether to include the second pixel, the two surrogates effectively compare the pooled scores of masks containing it (30/27) with those omitting it (23/27). Both select **11**, leaving an exact Dice regret of **1/27** at zero surrogate regret.

## What the paper establishes

- The softmax factorises. The optimal scores encode marginal inclusion probabilities over candidate predictions, while maximising expected Dice requires a joint decision.
- For each fixed shift and every dimension of at least two, two full-support distributions can have identical optimal scores and different unique optimal masks. A decoder using only those scores must fail on one of them.
- With sign decoding, worst-case regret can approach one. For additive costs, the manuscript derives a square-root regret bound.

The analysis concerns **instance-wise Dice** and the logistic constructions in [Mao, Mohri and Zhong, NeurIPS 2024, Eq. 17](https://proceedings.neurips.cc/paper_files/paper/2024/file/04ad66d02234541aac5143de7876e880-Paper-Conference.pdf) and [Mohri and Zhong, 2026, v1, Eq. 6 at τ = 0](https://arxiv.org/abs/2605.28767v1). The conclusion does not extend to ordinary soft Dice or methods optimising a ratio of population expectations. Section 3 states precisely which consistency bounds the example challenges.

## Reproduce the calculations

Use Python 3.10 or later. No third-party Python packages or datasets are required.

```sh
python3 anc/verify.py
```

The script uses rational arithmetic to check the two-pixel examples, reconstruct the thresholds in Figure 1 and verify pairs of full-support distributions for 2–6 labels. The general proofs are in the manuscript.

To rebuild the paper, install a full TeX Live distribution with pdfLaTeX, New TX and TikZ, then run

```sh
python3 build.py
```

The build verifies an extracted source bundle, compiles the PDF three times and checks for layout and reference warnings. It writes the paper under `output/pdf/` and a source archive with metadata under `output/arxiv/`.
