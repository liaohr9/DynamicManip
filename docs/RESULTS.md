# Validated results

The release candidate was validated on the stage-labelled mole-whacking workflow.

- Training data: 200 augmented episodes, split by episode into 160 train / 20 validation / 20 test.
- Model: 278.97M parameters, trained for 100 epochs.
- Held-out evaluation: all 7,080 samples from 20 test episodes.
- Stage accuracy: 93.23%.
- Matched-seed simulator evaluation: standard 8/20 successes; Taylor 10/20 successes.
- Taylor versus standard action MAE: 0.0003015.

The 20-pair simulator comparison is descriptive and is not large enough to establish statistical significance.

These figures are retained from the original release candidate and predate the
public latency-aware evaluator. This code change does not retroactively relabel
them as latency-aware measurements; updated success rates require a fresh
matched-seed evaluation.
