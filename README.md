# MOEA-RedBlue

**Exact and evolutionary red-teaming with certified hardening for multi-path knowledge hypergraph retrieval**

A multi-hop retriever over an n-ary knowledge graph can fall back on other reasoning paths, so a query fails only when every one of its paths has lost a fact. This repository answers two questions about that model:

- **Red team.** Which at most `K_max` facts should an attacker corrupt, trading disrupted queries against detectability?
- **Blue team.** Which `B` facts should a defender lock so that the *best* remaining attack is as weak as possible?

Both are answered exactly where the solver finishes. Where it does not, the defense comes with a proven lower bound and the gap is reported. Everything runs on a CPU. The paper is [`paper/MOEA_RedBlue_v2.pdf`](paper/MOEA_RedBlue_v2.pdf), built from `paper/main.tex`.

## Install and run

Python 3.13 was used; Lean and LaTeX are only needed for the proofs and the PDF.

```bash
pip install -r requirements.txt
python3 data/download_data.py          # JF17K and a 1,000-question HotpotQA sample, checksummed
pytest tests                           # under a minute

python3 src/experiments.py             # everything below, about an hour on 4 cores
python3 src/experiments.py --part blue-long   # optional, 30 more minutes: Synthetic, B = 10
python3 src/tables.py                  # LaTeX tables from results/*.csv
cd paper && pdflatex main && pdflatex main && mv main.pdf MOEA_RedBlue_v2.pdf && cd ..

lean lean/MoeaRedBlueProofs.lean       # Lean 4.37.1, no libraries
```

Parts can be run alone, for example `python3 src/experiments.py --dataset jf17k --part red --seeds 5`. This replaces the rows of that dataset in the files that the part writes in `results/`, and leaves the other files as they are. Run `blue`, `blue-random` and `blue-decomposed` with the same `--blue-seeds`, because the defense table combines them; the scripts refuse to draw it otherwise.

## Results

**Attack**, means over 30 runs, `K_max = 10`. JF17K and Synthetic use a new workload in every run; HotpotQA is one fixed workload. HV is the hypervolume as a share of the proven optimum; "max" is the largest number of disrupted queries.

| Method | Synthetic HV / max | JF17K HV / max | HotpotQA HV / max |
| :--- | :---: | :---: | :---: |
| Exact (proven on all 61 workloads) | 100% / 179.3 | 100% / 15.7 | 100% / 20.0 |
| MOEA-RedBlue | 96.6% / 172.1 | 96.7% / 14.9 | 95.1% / 18.6 |
| **MOEA+Greedy** (same, started from the greedy solutions) | **99.6% / 178.4** | **98.3% / 15.2** | **100% / 20.0** |
| First version's operators, reimplemented (MOEA-v1) | 81.1% / 140.7 | 77.7% / 11.5 | 72.1% / 13.5 |
| The same, stricter reading (MOEA-v1-top) | 83.0% / 144.6 | 87.9% / 13.1 | 92.2% / 17.8 |
| Count-Greedy (most newly disrupted queries) | 98.9% / 177.7 | 93.1% / 15.2 | 98.8% / 20.0 |
| Ratio-Greedy (the same per unit of cost) | 98.9% / 177.7 | 84.9% / 12.5 | 92.4% / 18.0 |
| Both-Greedy (joint front of the two) | 98.9% / 177.7 | 96.7% / 15.2 | 99.1% / 20.0 |

The first version's text leaves open how its "add" mutation picks a fact, so two readings are listed. The first version reported a lead over ratio-greedy on all three datasets. The stricter reading shows it on JF17K (22 of 30 runs), on HotpotQA in 25 of 30 runs but not on average, and on Synthetic in none; the other reading shows no lead on average anywhere. The workloads differ too, so neither reading is known to match the original code. The exact front takes 4 to 9 s on average, the evolutionary methods about 1 s, the greedy rules in the table less than 20 ms on average. Without greedy starts the evolutionary method is not the best heuristic: count-greedy beats it on HotpotQA, is at least as good on Synthetic and finds larger attacks on JF17K. MOEA+Greedy keeps every greedy solution, so its front is never worse than either greedy front, and it improved on their joint front in all 90 runs. Count-greedy, both-greedy, MOEA+Greedy, MOEA-v1-top and the ablation of the two new mutations were added after the first runs of the other methods had been seen. In the ablation, the gain of the new mutations on the two real datasets comes almost entirely from exchange, which combines exact single-fact gains with a choice among the ten best facts (the two effects were not separated); completing a whole query adds clearly to it only on Synthetic. Aware initialisation, duplicate demotion and crossover brought no benefit.

**Defense**: queries that the *optimal* attack still disrupts, means over 5 workloads (1 for HotpotQA). The criticality rule is averaged over ten evolutionary runs per workload. Coverage locks the facts used by the most queries, ties broken by the number of paths and then by lower cost; on JF17K it owes much to that tie-break (14.0 instead of 10.2 at B=20 with random ties). Every value is the damage of a proven optimal attack, and the optimal lock column is certified.

| Data | B | No lock | Optimal lock | Criticality (MOEA) | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: |
| JF17K | 5 | 15.6 | **10.6** | 12.4 | 13.6 |
| | 10 | 15.6 | **10.0** | 11.4 | 12.4 |
| | 20 | 15.6 | **10.0** | 10.0 | 10.2 |
| HotpotQA | 5 | 20 | **15** | 15.0 | 17 |
| | 10 | 20 | **10** | 12.1 | 12 |
| | 20 | 20 | **10** | 11.5 | 10 |
| Synthetic | 5 | 178.4 | **95.0** | 113.2 | 112.6 |
| | 10 | 178.4 | **69.2** | 89.5 | 83.8 |
| | 20 | 178.4 | **46.8** | 63.5 | 62.2 |

All 33 defense problems are solved. The general search (`--part blue`) certifies the 18 on JF17K and HotpotQA within 300 s, but only 6 of 15 on Synthetic. Synthetic is generated as separate blocks, so these five workloads split by design into 24 or 25 groups of queries that share no fact, and `--part blue-decomposed` uses that to solve all 15 in under 7 s each.

**A real retriever.** The structural attack overestimates lost answers under BM25. An attack stated on the retriever itself (`--part retriever-aware`) loses 11 / 21 / 51 answers with 10 / 20 / 50 paragraphs (proven optimal) and, averaged over 50 such optimal attacks per case, keeps over 90% of that on a TF-IDF ranker (single optimal attacks range lower). It needs the gold answers, and a simple greedy rule does as well. No language model was run.

Locking hub facts does not help on any dataset, because the queries here do not depend on hubs: the 20 most connected facts lie on no indexed path on Synthetic and JF17K, and about seven do on HotpotQA, each used by one question.

## What is and is not guaranteed

- **Proven by the solver.** "Exact" means that HiGHS proved optimality with a zero relative gap. Every returned attack is evaluated again outside the solver. The guarantee is subject to the solver's numerical tolerances.
- **Proven in Lean.** 36 theorems, plus helper lemmas, about the *model*: the first version's 19, unchanged from the proof file that accompanied it (which was not in this repository), and 17 new ones, including the criterion that makes a lock optimal. Lean does not verify the Python code, which is tested against brute force on small instances.
- **Not guaranteed.** The problems are NP-hard, so another graph may take too long. They are polynomial when the queries split into groups of bounded size and `K_max` is fixed; `src/decomposed.py` handles groups of up to 20 facts. The general lock search has a time limit, after which it returns bounds. The group method and the retriever attack also have one (300 s each from the command line); the other attack programs run until solved unless a `time_limit` is passed. The retriever's paths are fixed in advance, and the attacker is assumed to know them.
- **Lost evidence, not lost answers.** The model counts questions that lose every indexed reasoning path. With a BM25 retriever, far fewer questions fail than it predicts if one paragraph with the answer is enough; the retriever-based attack above is the answer to that, for retrievers only. Its agreement with "lost all complete paths" is mostly true by construction and is no validation.

## Changes from the first version

The repository used to contain a PDF, plots and two tables, but no code. The code here was written from the paper's description. Its numbers are **not** a reproduction of the first version's, because the original workloads were not available. The old files are in [`results/v1_unreproduced`](results/v1_unreproduced), and in `paper/` as `MOEA_RedBlue_IEEE_CEC.pdf` and `fig_*.pdf`. Claims that were corrected:

- `f1` with two or more fallback paths is *sometimes* not submodular, not always. A sufficient condition is now stated and proved.
- The old defense was measured with a heuristic attacker, which can only understate the damage that remains.
- "Formally verified defense" was too strong. The proofs cover the model.

## Layout

| Path | Content |
| :--- | :--- |
| `src/hypergraph.py` | Hypergraph, workloads and data loaders |
| `src/simulator.py` | Objectives, hypervolume, coverage |
| `src/exact.py` | Integer program for attacks and the full Pareto front |
| `src/decomposed.py` | Exact lock for workloads that split into small groups |
| `src/red_team.py` | MOEA-RedBlue, the first version's operators, baselines |
| `src/blue_team.py` | Optimal lock with bounds, heuristic locks |
| `src/retriever.py` | BM25 check and attacks on the retriever (BM25, TF-IDF) on HotpotQA |
| `src/experiments.py`, `src/figures.py`, `src/tables.py` | Runs, plots, LaTeX tables |
| `lean/MoeaRedBlueProofs.lean` | Proofs |
| `tests/` | Tests, many against brute force |

## Data and license

The code is under Apache-2.0. The datasets are downloaded from the [HypE](https://github.com/ServiceNow/HypE) and [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) repositories at fixed commits, and are not redistributed here.
