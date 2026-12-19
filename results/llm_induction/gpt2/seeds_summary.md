# Induction probe across 3 runs: gpt2

- revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- seeds: [0, 1, 2]
- sequences per run: 32
- half length: 32
- baseline induction loss: mean 0.341485 ± 0.057242

## Top heads by mean induction score

| layer | head | mean score | std | per-seed |
| --- | --- | --- | --- | --- |
| 5 | 5 | 0.925849 | 0.002139 | [0.9257115125656128, 0.9237827062606812, 0.928053617477417] |
| 7 | 10 | 0.904965 | 0.004033 | [0.9081699252128601, 0.9004361629486084, 0.9062888026237488] |
| 6 | 9 | 0.902994 | 0.006463 | [0.8993996381759644, 0.899127185344696, 0.9104558229446411] |
| 5 | 1 | 0.898076 | 0.010854 | [0.90414959192276, 0.8855449557304382, 0.9045337438583374] |
| 7 | 2 | 0.816999 | 0.002323 | [0.8162820339202881, 0.815119206905365, 0.8195965886116028] |

## Head ablations (heads selected in at least one run)

| layer | head | n runs | n top | n random | mean loss increase | std | mean score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 1 | 3 | 3 | 0 | 0.483878 | 0.034851 | 0.898076 |
| 7 | 6 | 1 | 0 | 1 | 0.437872 | 0.000000 | 0.047703 |
| 5 | 5 | 3 | 3 | 0 | 0.243545 | 0.011061 | 0.925849 |
| 0 | 3 | 1 | 0 | 1 | 0.240224 | 0.000000 | 0.000000 |
| 6 | 9 | 3 | 3 | 0 | 0.058059 | 0.012349 | 0.902994 |
| 6 | 3 | 1 | 0 | 1 | 0.032723 | 0.000000 | 0.001753 |
| 7 | 2 | 3 | 3 | 0 | 0.021373 | 0.006405 | 0.816999 |
| 7 | 8 | 2 | 0 | 2 | 0.000412 | 0.000762 | 0.000087 |
| 4 | 7 | 1 | 0 | 1 | -0.000852 | 0.000000 | 0.001023 |
| 8 | 4 | 1 | 0 | 1 | -0.001898 | 0.000000 | 0.000100 |
| 4 | 0 | 1 | 0 | 1 | -0.002846 | 0.000000 | 0.000000 |
| 2 | 10 | 1 | 0 | 1 | -0.042156 | 0.000000 | 0.002412 |
| 7 | 10 | 3 | 3 | 0 | -0.042357 | 0.003174 | 0.904965 |

## Random-head controls

- n: 9
- mean loss increase: 0.073766
- std: 0.159424

## Notes

- Induction probe only; no language-model training.
- Each seed uses independent random token sequences.
- Head ablation zeroes the head slice before the attention output projection.
- A high attention score does not by itself establish a causal role.
