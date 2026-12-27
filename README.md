# MOEA-RedBlue

**CPU-Native Multi-Objective Evolutionary Hypergraph Red-Teaming and Formally Verified Defense for Knowledge Graph Retrieval**

`MOEA-RedBlue` is a 100% CPU-native, zero-GPU, zero-API-cost framework for retrieval-level structural Red-Teaming and adaptive Blue-Team defense on n-ary knowledge graph (KG) hypergraphs with multi-path fallback.

## Highlights
- **100% CPU-Native Sparse Engine:** Built strictly on `numpy`, `scipy.sparse` (CSR/CSC), `multiprocessing`, `pandas`, `matplotlib`, and `pytest`. Evaluates 100 individuals per generation in `< 0.04s` on JF17K (98,008 hyperedges, 2,721 fallback paths).
- **Phase 1 (MOEA-RedTeam):** Evolves sparse hyperedge attack sets maximizing multi-path Blast Radius ($f_1$) and minimizing Stealth Cost ($f_2$) using 50/50 hypergraph-aware initialization, lock-preserving set crossover, 3-mode structural mutation (`Add` / `Remove` / `Swap`), and duplicate-demoting crowding distance.
- **Phase 2 (MOEA-Blue Defense):** Aggregates criticality weights across the Red-Team Pareto front $\mathcal{P}^*$ to select top-$B$ hardened hyperedges, reducing adaptive re-attack blast radius by up to **+27.24%** on JF17K and **+16.46%** on Synthetic at $B=20$.
- **Lean 4.37.1 Formal Verification:** `lean/MoeaRedBlueProofs.lean` contains **19 kernel-verified theorems** (0 errors, 0 warnings, 0 `sorry`, strictly standard axioms) proving vectorized evaluation equivalence, non-submodularity under multi-path fallback, stealth cost algebra, Pareto dominance strict partial order, lock-preserving crossover, Blue-Team antitonicity, and 2D hypervolume monotonicity.

## Repository Structure
- `src/`: Core hypergraph data loader, sparse retrieval simulator, `MOEA-RedTeam` + baselines, `MOEA-Blue` defense, and CLI experiment runner.
- `data/download_data.py`: Reproducible downloader for real-world JF17K and HotpotQA datasets.
- `tests/test_sanity.py`: Unit and sanity test suite (7/7 passing).
- `lean/MoeaRedBlueProofs.lean`: Standalone Lean 4.37.1 formal proofs of all 19 theorems.
- `results/`: Reproducible benchmark CSVs and plots for Synthetic Hub-Trap, JF17K, and HotpotQA.
- `paper/`: Full IEEE CEC format paper (`MOEA_RedBlue_IEEE_CEC.pdf` and LaTeX source with complete Appendix proofs).

## Quick Start
```bash
# 1. Run sanity tests
pytest tests/test_sanity.py

# 2. Download real datasets (JF17K and HotpotQA)
python3 data/download_data.py

# 3. Reproduce full 5-seed benchmark on JF17K
python3 src/experiments.py --dataset jf17k --seeds 5

# 4. Verify Lean 4 proofs
lean lean/MoeaRedBlueProofs.lean
```

## Summary Results (5 Seeds, $N=100$, $G=50$, $K_{\max}=10$)

| Dataset | Method | Hypervolume ($\uparrow$) | Max $f_1$ ($\uparrow$) | Mean Time/Gen |
| :--- | :--- | :---: | :---: | :---: |
| **Synthetic** | **MOEA-RedBlue** | **0.2264 ± 0.0007** | **0.2795 ± 0.0011** | 0.0179s |
| **Synthetic** | Ratio-Greedy | 0.2152 ± 0.0000 | 0.2700 ± 0.0000 | 0.0167s |
| **Synthetic** | Standard-NSGA-II | 0.1735 ± 0.0221 | 0.2115 ± 0.0292 | 0.0092s |
| **JF17K** | **MOEA-RedBlue** | **0.0120 ± 0.0003** | **0.0146 ± 0.0005** | 0.0399s |
| **JF17K** | Ratio-Greedy | 0.0103 ± 0.0000 | 0.0120 ± 0.0000 | 0.2619s |
| **JF17K** | Standard-NSGA-II | 0.0067 ± 0.0018 | 0.0086 ± 0.0027 | 0.0096s |
| **HotpotQA** | **MOEA-RedBlue** | **0.0076 ± 0.0000** | **0.0100 ± 0.0000** | 0.0301s |
| **HotpotQA** | Ratio-Greedy | 0.0076 ± 0.0000 | 0.0100 ± 0.0000 | 0.2579s |
| **HotpotQA** | Standard-NSGA-II | 0.0038 ± 0.0011 | 0.0047 ± 0.0016 | 0.0101s |

## License
Apache-2.0
