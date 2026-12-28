| Compared method | ACC↑ diff | wins | p-value | ΔEO↓ diff | wins | p-value | ΔSP↓ diff | wins | p-value |
|---|---|---|---|---|---|---|---|---|---|
| adv_learning-kshot | +3.70 | 12/16 | 0.0131 | -7.07 | 16/16 | 0.0000 | -6.60 | 16/16 | 0.0000 |
| cls_only-kshot | +3.89 | 12/16 | 0.0110 | -7.48 | 16/16 | 0.0000 | -6.83 | 16/16 | 0.0000 |
| fprompt | +2.17 | 11/16 | 0.1754 | -1.38 | 10/16 | 0.0386 | -1.37 | 10/16 | 0.0443 |
| gpf | +1.47 | 8/16 | 0.8209 | -2.54 | 16/16 | 0.0000 | -2.71 | 15/16 | 0.0001 |
| gpf_plus | +0.42 | 6/16 | 0.9799 | -1.81 | 13/16 | 0.0092 | -1.65 | 11/16 | 0.0250 |
| graphprompt | +3.46 | 10/16 | 0.2114 | -8.08 | 16/16 | 0.0000 | -8.24 | 16/16 | 0.0000 |
| selfpro | +0.45 | 8/16 | 0.5966 | -2.69 | 16/16 | 0.0000 | -2.27 | 15/16 | 0.0001 |

diff = ADPrompt − compared method (in %), mean over the settings; wins = settings in which ADPrompt is better;
p-value: two-sided Wilcoxon signed-rank test over the settings.
