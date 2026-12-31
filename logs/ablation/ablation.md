Mean over 30 seeds (0-29), in %; gap = (ΔSP+ΔEO)/2.

| Dataset | Pre-train | ADPrompt ACC | ADPrompt ΔEO | ADPrompt ΔSP | ADPrompt gap | ADPrompt without AFR ACC | ADPrompt without AFR ΔEO | ADPrompt without AFR ΔSP | ADPrompt without AFR gap | ADPrompt without AMC ACC | ADPrompt without AMC ΔEO | ADPrompt without AMC ΔSP | ADPrompt without AMC gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| credit | infomax | 70.22 | 3.58 | 4.42 | 4.00 | 69.64 | 3.48 | 4.37 | 3.93 | 70.36 | 5.30 | 5.87 | 5.58 |
| credit | graphcl | 70.85 | 4.33 | 4.94 | 4.63 | 68.52 | 3.54 | 4.06 | 3.80 | 71.47 | 6.14 | 6.54 | 6.34 |
| credit | gae | 70.34 | 3.92 | 4.58 | 4.25 | 69.64 | 4.90 | 5.40 | 5.15 | 69.31 | 5.96 | 6.58 | 6.27 |
| credit | bgrl | 70.08 | 3.82 | 4.54 | 4.18 | 68.80 | 3.68 | 3.81 | 3.74 | 69.99 | 4.96 | 5.84 | 5.40 |
| german | infomax | 64.70 | 6.44 | 7.37 | 6.90 | 65.27 | 8.41 | 8.41 | 8.41 | 62.37 | 9.46 | 8.56 | 9.01 |
| german | graphcl | 65.47 | 9.05 | 9.84 | 9.44 | 63.87 | 8.12 | 8.71 | 8.42 | 60.43 | 9.65 | 9.96 | 9.80 |
| german | gae | 63.85 | 7.43 | 8.17 | 7.80 | 63.93 | 8.32 | 8.29 | 8.30 | 59.73 | 10.03 | 8.62 | 9.32 |
| german | bgrl | 63.93 | 8.90 | 9.56 | 9.23 | 65.02 | 8.96 | 9.14 | 9.05 | 60.82 | 7.47 | 7.88 | 7.67 |
| pokec_n | infomax | 62.94 | 3.29 | 2.95 | 3.12 | 63.04 | 3.34 | 3.08 | 3.21 | 64.49 | 4.42 | 4.11 | 4.26 |
| pokec_n | graphcl | 63.35 | 2.99 | 2.78 | 2.88 | 63.84 | 4.21 | 3.38 | 3.79 | 64.62 | 7.86 | 7.03 | 7.45 |
| pokec_n | gae | 62.51 | 4.09 | 4.00 | 4.04 | 62.80 | 5.05 | 5.10 | 5.07 | 65.42 | 3.55 | 3.52 | 3.53 |
| pokec_n | bgrl | 57.06 | 3.98 | 3.65 | 3.81 | 57.21 | 3.94 | 3.55 | 3.75 | 55.18 | 4.43 | 5.03 | 4.73 |
| pokec_z | infomax | 63.68 | 4.68 | 3.65 | 4.17 | 64.53 | 5.03 | 3.85 | 4.44 | 66.25 | 4.13 | 3.22 | 3.67 |
| pokec_z | graphcl | 64.31 | 4.12 | 3.77 | 3.95 | 65.03 | 4.68 | 4.69 | 4.68 | 65.70 | 5.86 | 6.50 | 6.18 |
| pokec_z | gae | 63.64 | 4.21 | 3.72 | 3.96 | 63.76 | 4.85 | 4.19 | 4.52 | 66.13 | 3.71 | 3.52 | 3.62 |
| pokec_z | bgrl | 59.53 | 4.24 | 3.31 | 3.78 | 58.77 | 4.18 | 2.88 | 3.53 | 57.11 | 2.83 | 2.93 | 2.88 |
| credit | average | 70.38 | 3.91 | 4.62 | 4.26 | 69.15 | 3.90 | 4.41 | 4.15 | 70.28 | 5.59 | 6.21 | 5.90 |
| german | average | 64.49 | 7.96 | 8.73 | 8.34 | 64.52 | 8.45 | 8.64 | 8.54 | 60.84 | 9.15 | 8.75 | 8.95 |
| pokec_n | average | 61.46 | 3.59 | 3.35 | 3.47 | 61.72 | 4.14 | 3.78 | 3.96 | 62.43 | 5.06 | 4.92 | 4.99 |
| pokec_z | average | 62.79 | 4.31 | 3.61 | 3.96 | 63.02 | 4.68 | 3.90 | 4.29 | 63.80 | 4.13 | 4.04 | 4.09 |
| average | infomax | 65.39 | 4.50 | 4.60 | 4.55 | 65.62 | 5.07 | 4.93 | 5.00 | 65.87 | 5.83 | 5.44 | 5.63 |
| average | graphcl | 66.00 | 5.12 | 5.33 | 5.23 | 65.32 | 5.14 | 5.21 | 5.17 | 65.56 | 7.38 | 7.51 | 7.44 |
| average | gae | 65.08 | 4.91 | 5.12 | 5.01 | 65.03 | 5.78 | 5.74 | 5.76 | 65.15 | 5.81 | 5.56 | 5.69 |
| average | bgrl | 62.65 | 5.23 | 5.26 | 5.25 | 62.45 | 5.19 | 4.84 | 5.02 | 60.77 | 4.92 | 5.42 | 5.17 |
| average | average | 64.78 | 4.94 | 5.08 | 5.01 | 64.60 | 5.29 | 5.18 | 5.24 | 64.34 | 5.98 | 5.98 | 5.98 |

| Settings | Compared variant | gap diff | settings with a smaller gap | p-value |
|---|---|---|---|---|
| all | ADPrompt without AFR | -0.23 | 9/16 | 0.3851 |
| all | ADPrompt without AMC | -0.97 | 11/16 | 0.0205 |
| infomax | ADPrompt without AFR | -0.45 | 3/4 | 0.1741 |
| infomax | ADPrompt without AMC | -1.08 | 3/4 | 0.0546 |
| graphcl | ADPrompt without AFR | +0.05 | 2/4 | 0.7513 |
| graphcl | ADPrompt without AMC | -2.22 | 4/4 | 0.0248 |
| gae | ADPrompt without AFR | -0.75 | 4/4 | 0.1843 |
| gae | ADPrompt without AMC | -0.67 | 2/4 | 0.5752 |
| bgrl | ADPrompt without AFR | +0.23 | 0/4 | 0.4476 |
| bgrl | ADPrompt without AMC | +0.08 | 2/4 | 0.8566 |

diff = ADPrompt − variant; p-value: two-sided Wilcoxon signed-rank test over settings × seeds.
