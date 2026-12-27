# MOEA-RedBlue

**Exact and evolutionary red-teaming with certified hardening for multi-path knowledge hypergraph retrieval**

A multi-hop retriever over an n-ary knowledge graph can fall back on other reasoning paths, so a query fails only when every one of its paths has lost a fact. This repository answers two questions about that model:

- **Red team.** Which at most `K_max` facts should an attacker corrupt, trading disrupted queries against detectability?
- **Blue team.** Which `B` facts should a defender lock so that the *best* remaining attack is as weak as possible?

Both are answered exactly where the solver finishes. Where it does not, the defense comes with a proven lower bound and the gap is reported. Everything runs on a CPU. The paper is [`paper/MOEA_RedBlue_v2.pdf`](paper/MOEA_RedBlue_v2.pdf).

## Install and run

Python 3.13 was used; Lean and LaTeX are only needed for the proofs and the PDF.

```bash
pip install -r requirements.txt
python3 data/download_data.py          # JF17K and a 1,000-question HotpotQA sample, checksummed
pytest tests                           # about 15 s

python3 src/experiments.py             # everything below, about an hour on 4 cores
python3 src/tables.py                  # LaTeX tables from results/*.csv
cd paper && pdflatex main && pdflatex main

lean lean/MoeaRedBlueProofs.lean       # Lean 4.37.1, no libraries
```

Parts can be run alone, for example `python3 src/experiments.py --dataset jf17k --part red --seeds 5`. This overwrites the matching files in `results/`.

## Results

_The defense runs are still in progress; this section is filled in when they finish._

## What is and is not guaranteed

- **Proven by the solver.** "Exact" means that HiGHS proved optimality with a zero relative gap. Every returned attack is evaluated again outside the solver. The guarantee is subject to the solver's numerical tolerances.
- **Proven in Lean.** 36 theorems, plus helper lemmas, about the *model*: the first version's 19, unchanged, and 17 new ones, including the criterion that makes a lock optimal. Lean does not verify the Python code, which is tested against brute force on small instances.
- **Not guaranteed.** The problems are NP-hard, so another graph may take too long; the program then returns bounds. The retriever's paths are fixed in advance, and the attacker is assumed to know them.
- **A pessimistic model.** A BM25 retriever on the same questions loses far fewer answers than the model predicts (see the paper).

## Changes from the first version

The repository used to contain a PDF, plots and two tables, but no code. The code here was written from the paper's description. Its numbers are **not** a reproduction of the first version's, because the original workloads were not available. The old files are in [`results/v1_unreproduced`](results/v1_unreproduced) and `paper/MOEA_RedBlue_IEEE_CEC.pdf`. Claims that were corrected:

- `f1` with two or more fallback paths is *sometimes* not submodular, not always. The condition is now stated and proved.
- The old defense was measured with a heuristic attacker, which can only understate the damage that remains.
- "Formally verified defense" was too strong. The proofs cover the model.

## Layout

| Path | Content |
| :--- | :--- |
| `src/hypergraph.py` | Hypergraph, workloads and data loaders |
| `src/simulator.py` | Objectives, hypervolume, coverage |
| `src/exact.py` | Integer program for attacks and the full Pareto front |
| `src/red_team.py` | MOEA-RedBlue, the first version's operators, baselines |
| `src/blue_team.py` | Optimal lock with bounds, heuristic locks |
| `src/retriever.py` | BM25 check on HotpotQA |
| `src/experiments.py`, `src/figures.py`, `src/tables.py` | Runs, plots, LaTeX tables |
| `lean/MoeaRedBlueProofs.lean` | Proofs |
| `tests/` | Tests, many against brute force |

## Data and license

The code is under Apache-2.0. The datasets are downloaded from the [HypE](https://github.com/ServiceNow/HypE) and [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG) repositories at fixed commits, and are not redistributed here.
