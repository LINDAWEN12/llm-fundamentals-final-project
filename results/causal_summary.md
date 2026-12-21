# Causal verification summary (C)

> `attention/MLP loss Δ = ablated - baseline`; positive means ablation hurts.
> `patch effect accuracy = patched - corrupt`; positive means recovery.
> For failed runs (test acc near chance), negative ablation loss Δ is expected
> because the baseline loss is already large; use baseline / Fourier columns instead.
> `top head` is the head with the largest individual loss increase, not a claim
> that it is the only circuit component. `h0 all` patching is a trivial input
> restoration and is not used as a circuit claim.

| run | condition | p | test acc | Fourier restricted acc | Fourier excluded acc | attention loss Δ | MLP loss Δ | significant neuron-group loss Δ | top head (loss Δ) | patch attn_out last acc effect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `modadd_p113_seed0` | baseline | 113 | 1.0000 | 1.0000 | 0.0148 | 25.62 | 4.72 | 4.70 | 3 (16.19) | 1.000 |
| `modadd_p113_seed1` | baseline | 113 | 1.0000 | 1.0000 | 0.0088 | 4.82 | 4.67 | 4.29 | 1 (3.79) | 1.000 |
| `modadd_p113_seed2` | baseline | 113 | 1.0000 | 1.0000 | 0.0096 | 8.49 | 4.66 | 3.56 | 3 (6.00) | 1.000 |
| `modadd_p113_df50_seed0` | data_fraction=0.5 | 113 | 1.0000 | 1.0000 | 0.0092 | 4.83 | 4.59 | 6.63 | 0 (5.50) | 1.000 |
| `modadd_p113_df20_seed0` | data_fraction=0.2 | 113 | 0.0135 | 0.1133 | 0.0034 | -26.85 | -25.26 | -20.71 | 0 (-2.62) | -0.004 |
| `modadd_p113_wd0p1_seed0` | wd=0.1 | 113 | 0.9737 | 0.9909 | 0.0078 | 4.72 | 5.67 | 9.48 | 3 (0.59) | 0.984 |
| `modadd_p113_wd5_seed0` | wd=5 | 113 | 1.0000 | 1.0000 | 0.0054 | 5.64 | 4.67 | 3.71 | 1 (12.77) | 1.000 |
| `modadd_p113_shuffled_seed0` | shuffled-label | 113 | 0.0102 | 0.0086 | 0.0098 | -27.41 | -21.50 | -21.32 | 1 (-2.59) | -0.012 |
| `modadd_p53_wd5_seed0` | P=53 wd=5 | 53 | 1.0000 | 1.0000 | 0.0259 | 27.38 | 3.32 | 3.32 | 3 (2.38) | 1.000 |
| `modadd_p31_smoke` | P=31 smoke | 31 | 0.6445 | 1.0000 | 0.0146 | 2.59 | 1.72 | 3.79 | 2 (2.19) | 0.629 |

Per-run details: `results/{run_id}/causal/{ablation,controls,patching,summary}.*`.
