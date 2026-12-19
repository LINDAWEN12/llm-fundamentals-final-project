# Induction head probe: gpt2

- revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- resolved revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- sequences: 32
- half length: 32 (total 64)
- seed: 1
- device: cpu
- baseline induction loss: 0.406711

## Top induction heads

| rank | layer | head | induction score |
| --- | --- | --- | --- |
| 1 | 5 | 5 | 0.923783 |
| 2 | 7 | 10 | 0.900436 |
| 3 | 6 | 9 | 0.899127 |
| 4 | 5 | 1 | 0.885545 |
| 5 | 7 | 2 | 0.815119 |

## Head ablations

| layer | head | random control | baseline loss | ablated loss | loss increase |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | False | 0.406711 | 0.655303 | 0.248593 |
| 7 | 10 | False | 0.406711 | 0.367927 | -0.038784 |
| 6 | 9 | False | 0.406711 | 0.477421 | 0.070710 |
| 5 | 1 | False | 0.406711 | 0.869074 | 0.462364 |
| 7 | 2 | False | 0.406711 | 0.426203 | 0.019493 |
| 2 | 10 | True | 0.406711 | 0.364555 | -0.042156 |
| 7 | 8 | True | 0.406711 | 0.407661 | 0.000950 |
| 6 | 3 | True | 0.406711 | 0.439434 | 0.032723 |

## Notes

- No language-model training; inference and head ablations only.
- Induction score: mean attention from the second occurrence of a token
  to the token that followed its first occurrence.
- Head ablation zeroes the head slice before the attention output projection.
- `tiny-gpt2` uses random weights and exists only for code-path tests.
