# Datasets

Every dataset consists of a node table (`.csv`, one row per node) and an edge list (`.txt`, one
edge per line). They are loaded by `adprompt/data.py`.

| Dataset | Files | Source |
|---|---|---|
| Credit defaulter | `credit/credit.csv`, `credit/credit_edges.txt` | [NIFTY](https://github.com/chirag126/nifty) (Yeh & Lien, 2009) |
| German credit | `german/german.csv`, `german/german_edges.txt` | [NIFTY](https://github.com/chirag126/nifty) (Dua & Graff, 2017) |
| Pokec-z | `pokec/region_job.csv`, `pokec/region_job_relationship.txt` | [FairGNN](https://github.com/EnyanDai/FairGNN) (Dai & Wang, 2021) |
| Pokec-n | `pokec/region_job_2.csv`, `pokec/region_job_2_relationship.txt` | [FairGNN](https://github.com/EnyanDai/FairGNN) (Dai & Wang, 2021) |

## Format and preprocessing

- **Credit / German.** The edge lists index nodes by their 0-based row in the node table (the
  `user_id` column is `row + 1` and is not used). Features are all columns except the identifier,
  the task label, and `Single` (Credit) or `OtherLoansAtStore`, `PurposeOfLoan` (German).
- **Pokec.** The edge lists use the `user_id` values of the node table. Features are all columns
  except the identifier and the task label. The binary label is the working field
  (`I_am_working_in_field`): `-1` marks unlabeled nodes, which stay in the graph, and all values
  above 1 are merged into class 1.
- The sensitive attribute (`Age`, `Gender`, `region`) is kept as an input feature. Non-binary
  feature columns are z-scored; binary columns are left unchanged.
- Edges are symmetrized and de-duplicated; self-loops are removed.
- For the multi-class task the corresponding label column (see the main README) is removed from the
  features in addition to the binary label.

Statistics as loaded by this code (binary task):

| Dataset | Nodes | Labeled nodes | Undirected edges | Features |
|---|---|---|---|---|
| Credit | 30,000 | 30,000 | 137,377 | 13 |
| German | 1,000 | 1,000 | 21,742 | 27 |
| Pokec-z | 67,796 | 10,262 | 617,958 | 277 |
| Pokec-n | 66,569 | 8,797 | 517,047 | 266 |

The Pokec edge-list files contain 882,765 (Pokec-z) and 729,129 (Pokec-n) directed entries.
