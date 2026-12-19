# Induction head probe: gpt2

- revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- resolved revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- sequences: 32
- half length: 32 (total 64)
- seed: 2
- device: cpu
- baseline induction loss: 0.318140

## Top induction heads

| rank | layer | head | induction score |
| --- | --- | --- | --- |
| 1 | 5 | 5 | 0.928054 |
| 2 | 6 | 9 | 0.910456 |
| 3 | 7 | 10 | 0.906289 |
| 4 | 5 | 1 | 0.904534 |
| 5 | 7 | 2 | 0.819597 |

## Head ablations

| layer | head | random control | baseline loss | ablated loss | loss increase |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | False | 0.318140 | 0.569322 | 0.251182 |
| 6 | 9 | False | 0.318140 | 0.375572 | 0.057432 |
| 7 | 10 | False | 0.318140 | 0.274703 | -0.043437 |
| 5 | 1 | False | 0.318140 | 0.842227 | 0.524087 |
| 7 | 2 | False | 0.318140 | 0.346649 | 0.028508 |
| 4 | 7 | True | 0.318140 | 0.317288 | -0.000852 |
| 0 | 3 | True | 0.318140 | 0.558364 | 0.240224 |
| 7 | 8 | True | 0.318140 | 0.318013 | -0.000127 |

## Notes

- No language-model training; inference and head ablations only.
- Induction score: mean attention from the second occurrence of a token
  to the token that followed its first occurrence.
- Head ablation zeroes the head slice before the attention output projection.
- `tiny-gpt2` uses random weights and exists only for code-path tests.
