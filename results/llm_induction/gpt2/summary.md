# Induction head probe: gpt2

- revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- resolved revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- sequences: 32
- half length: 32 (total 64)
- seed: 0
- device: cpu
- baseline induction loss: 0.299606

## Top induction heads

| rank | layer | head | induction score |
| --- | --- | --- | --- |
| 1 | 5 | 5 | 0.925712 |
| 2 | 7 | 10 | 0.908170 |
| 3 | 5 | 1 | 0.904150 |
| 4 | 6 | 9 | 0.899400 |
| 5 | 7 | 2 | 0.816282 |

## Head ablations

| layer | head | random control | baseline loss | ablated loss | loss increase |
| --- | --- | --- | --- | --- | --- |
| 5 | 5 | False | 0.299606 | 0.530466 | 0.230861 |
| 7 | 10 | False | 0.299606 | 0.254756 | -0.044850 |
| 5 | 1 | False | 0.299606 | 0.764788 | 0.465182 |
| 6 | 9 | False | 0.299606 | 0.345641 | 0.046036 |
| 7 | 2 | False | 0.299606 | 0.315725 | 0.016119 |
| 7 | 6 | True | 0.299606 | 0.737477 | 0.437872 |
| 4 | 0 | True | 0.299606 | 0.296760 | -0.002846 |
| 8 | 4 | True | 0.299606 | 0.297708 | -0.001898 |

## Notes

- No language-model training; inference and head ablations only.
- Induction score: mean attention from the second occurrence of a token
  to the token that followed its first occurrence.
- Head ablation zeroes the head slice before the attention output projection.
- `tiny-gpt2` uses random weights and exists only for code-path tests.
