# Evolutionary Simulation of Genetic Code Origins (GPU-Accelerated)

A PyTorch/CUDA-accelerated evolutionary algorithm reproducing the findings of **Błażej et al., *BMC Bioinformatics* (2019)** — *"The influence of different types of translational inaccuracies on the genetic code structure."*

> **Project Origin:** This project was originally started in Python during my bioinformatics research internship at the **Department of Genomics, University of Wrocław (July–September 2018)**, where the original study was being developed. It has now been refactored, vectorized, and open-sourced with **PyTorch GPU acceleration (`float64` double precision)**, achieving over a 15× speedup while reproducing the full 35,000–50,000 generation evolutionary trajectories. Since the original simulation source code from the publication was not publicly released, this repository provides an open, independent implementation of the model.

---

## Table of Contents
- [Scientific Background & Methodology](#scientific-background--methodology)
- [Key Technical Learnings](#key-technical-learnings)
- [Reproduced Results](#reproduced-results)
- [Generated Figures & Heatmaps](#generated-figures--heatmaps)
- [Installation & Usage](#installation--usage)
- [Repository Structure](#repository-structure)
- [Citation](#citation)

---

## Scientific Background & Methodology

How did the Standard Genetic Code (SGC) evolve from a noisy, ambiguous primitive translation system into a structured, error-minimizing table of 64 codons and 21 labels (20 canonical amino acids + stop signal)?

This simulation models a population of $N = 1,000$ candidate genetic codes, where each individual is represented as a $64 \times 21$ row-stochastic probability matrix $\mathcal{P} = [P(l \mid c)]$, initialized from a uniform random distribution (high initial Shannon entropy $H(\mathcal{P}) \approx 182$).

### 1. Translational Inaccuracy Regimes ($M_1, M_2, M_3$)
Each codon $c$ has a translational error neighborhood $N(c)$ representing misreading during translation:
* **Model $M_1$ (Wobble-like tolerance):** Errors occur exclusively at the **3rd codon position** ($|N(c)| = 4$).
* **Model $M_2$:** Errors occur at the **1st or 2nd codon positions** ($|N(c)| = 7$).
* **Model $M_3$:** Errors occur across **all three codon positions** ($|N(c)| = 10$).

### 2. Stochastic Fitness via Vectorized HMM Forward Algorithm
Evaluating the probability of correctly translating a sequence of all 21 labels naively requires summing over $|N(c)|^{21}$ paths. Following Błażej et al. (2019), fitness is computed using a **modified Forward Algorithm** (adapted from Hidden Markov Models, Rabiner & Juang, 1986), reducing time complexity to $O(21 \cdot |N(c)|^2)$ per Monte Carlo sample. On GPU, neighborhood probability sums $S(c, l) = \sum_{u \in N(c)} P(l \mid u)$ are precomputed across all 64 codons simultaneously in `torch.float64` to eliminate Python loops and prevent floating-point underflow.

### 3. Evolutionary Algorithm (EA) Operators
Across 35,000 generations, the population evolves under:
* **Elitism:** Preserves the highest-fitness matrix in every generation.
* **Tournament Selection ($k = 3$):** Provides scale-invariant selection pressure across different neighborhood sizes ($|N(c)| \in \{4, 7, 10\}$).
* **Uniform Row-Wise Crossover ($p_c = 0.50$):** Exchanges codon probability rows between parent matrices, allowing independently evolved codon blocks to recombine.
* **Multi-Row Gaussian Perturbation ($p_m = 0.25$, $\sigma = 0.20$):** Perturbs 3 random codon rows per mutated individual followed by clipping and row renormalization.

### 4. Graph-Theoretic Evaluation (MLGP)
Evolved probability matrices are converted into hard partitions via **Maximum Likelihood Graph Partitioning (MLGP)** ($\arg\max_l P(l \mid c)$) on the 64-vertex point-mutation graph (degree 9 per codon) and evaluated using:
* **Shannon Code Entropy $H(\mathcal{P})$:** Measures remaining translational ambiguity.
* **Average Coding Strength $\Psi(\mathcal{C})$:** Mean assignment confidence within each cluster.
* **Average Graph Conductance $\Phi(\mathcal{C})$:** Ratio of non-synonymous point mutations leaving a cluster to total cluster volume (lower $\Phi$ = higher robustness to point mutations).

---

## Key Technical Learnings

1. **Numerical Stability in Long Product Chains:** Multiplying 21 neighborhood probabilities yields values on the order of $10^{-16}$ to $10^{-7}$. Using `torch.float64` (double precision) and normalizing neighborhood sums by $|N(c)|$ prevents underflow and keeps fitness scales consistent across $M_1$, $M_2$, and $M_3$.
2. **Arithmetic vs. Geometric Monte Carlo Averaging:** Averaging stochastic fitness in log-space (geometric mean) penalizes single-sample zeros too harshly, causing premature freezing into suboptimal blocks. Arithmetic averaging across $K = 128$ parallel Monte Carlo draws per generation accurately preserves the selection gradient needed to form 4-codon wobble blocks.
3. **Role of Crossover in Block Formation:** Point-wise row mutations alone require tens of thousands of generations to align 4-codon families. Adding uniform row-wise crossover accelerates convergence and allows $M_1$ to approach the theoretical conductance lower bound ($0.7724$).
4. **Vectorizing Graph Operations in PyTorch:** Replacing sequential `torch.gather` loops with precomputed neighborhood tensor contractions (`pop[:, neighborhoods, :].sum(dim=2)`) unlocks massive GPU parallelism.

---

## Reproduced Results

The simulation successfully reproduces the core robustness hierarchy from **Błażej et al. (2019)**:

$$\Phi(M_1) < \Phi(\text{SGC}) \le \Phi(M_2) < \Phi(M_3)$$

| Model / Code | Error Regime | Final Entropy $H(\mathcal{P})$ | Coding Strength $\Psi(\mathcal{C})$ | Graph Conductance $\Phi(\mathcal{C})$ | Evolved Block Size Distribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Theoretical Min** | Optimal Graph Partition | — | — | `0.7724` | — |
| **Model $M_1$** | 3rd position (`|N|=4`) | `57.83` | `0.6495` | **`0.7778`** | `{1: 2, 2: 5, 3: 4, 4: 10}` |
| **Standard Code (SGC)** | Biological Reference | `0.00` | `1.0000` | **`0.8113`** | `{1: 2, 2: 9, 3: 2, 4: 5, 6: 3}` |
| **Model $M_2$** | 1st/2nd position (`|N|=7`) | `67.41` | `0.6036` | **`0.8113`** | `{1: 1, 2: 6, 3: 5, 4: 9}` |
| **Model $M_3$** | All positions (`|N|=10`) | `67.38` | `0.6247` | **`0.8220`** | `{1: 2, 2: 3, 3: 10, 4: 4, 5: 2}` |

### Key Findings
* **Wobble tolerance drives block degeneracy:** Only when translational errors are restricted to the 3rd codon position ($M_1$) does the code self-organize into **10 four-codon blocks** and **5 two-codon blocks** sharing identical first two nucleotides (`NNT/NNC/NNA/NNG`), achieving higher point-mutation robustness ($\Phi = 0.7778$) than the natural Standard Genetic Code ($\Phi = 0.8113$).
* **1st/2nd position errors disrupt structure:** Under $M_2$ and $M_3$, translational noise prevents clean 3rd-position grouping, leading to higher residual entropy and worse point-mutation conductance.

---

## Generated Figures & Heatmaps

### Canonical & MLGP Cluster-Sorted Probability Heatmaps (Fig. 6)
![Canonical Heatmaps](results/genetic_code_heatmaps_canonical.png)
![Clustered Heatmaps](results/genetic_code_heatmaps_clustered.png)

### Entropy Convergence & Graph Conductance Comparison (Fig. 2 & Fig. 4)
![Entropy Convergence](results/genetic_code_entropy.png)
![Conductance Comparison](results/genetic_code_conductance_comparison.png)

### Codon Block Size Distribution (Fig. 5)
![Block Size Distribution](results/genetic_code_block_sizes.png)

---

## Installation & Usage

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com<your-username>/genetic-code-evolution-ea.git
cd genetic-code-evolution-ea
pip install -r requirements.txt
```

### 2. Run the full simulation, plotting, and CSV export
```bash
python main.py
```
The script automatically detects an available NVIDIA CUDA GPU (falling back to 16-thread CPU execution if no GPU is present) and outputs all publication figures and tables into the `results/` directory:
* `results/genetic_code_heatmaps_canonical.png` — $64 \times 21$ probability heatmaps in canonical codon order (`TTT`–`GGG`, reproducing Fig. 6).
* `results/genetic_code_heatmaps_clustered.png` — Heatmaps sorted by MLGP cluster size to highlight diagonal block structure.
* `results/genetic_code_entropy.png` — Code entropy convergence curves $H(\mathcal{P})$ across generations (reproducing Fig. 2).
* `results/genetic_code_conductance_comparison.png` — Conductance comparison verifying $\Phi(M_1) < \Phi(\text{SGC}) \le \Phi(M_2) < \Phi(M_3)$ (reproducing Fig. 4).
* `results/genetic_code_block_sizes.png` — Block size frequency distributions across models (reproducing Fig. 5).
* `results/genetic_code_codon_tables.csv` & `results/genetic_code_full_matrices.csv` — Exported codon assignments and full probability matrices.

---

## Repository Structure

```text
genetic-code-evolution-ea/
├── main.py                  # Entry point to run M1, M2, M3 experiments and export results
├── requirements.txt         # Python dependencies (PyTorch, NumPy, Matplotlib)
├── LICENSE                  # MIT License
├── .gitignore               # Ignores virtual environments, cache, and temporary outputs
└── src/
    ├── __init__.py
    ├── model.py             # Codon spaces, vectorized Forward Algorithm, EA operators, MLGP metrics
    └── visualization.py     # Heatmaps, entropy curves, conductance & block-size plots, CSV exporter
```

---

## Citation

If you use this code or build upon this work, please cite the original paper by Błażej et al.:

```bibtex
@article{blazej2019influence,
  title={The influence of different types of translational inaccuracies on the genetic code structure},
  author={B{\l}a{\.z}ej, Pawe{\l} and Wnetrzak, Ma{\l}gorzata and Mackiewicz, Dorota and Mackiewicz, Pawe{\l}},
  journal={BMC Bioinformatics},
  volume={20},
  number={1},
  pages={114},
  year={2019},
  publisher={BioMed Central},
  doi={10.1186/s12859-019-2661-4}
}
```
