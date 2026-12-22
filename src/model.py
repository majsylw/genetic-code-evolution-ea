import itertools
import time
import numpy as np
import torch

BASES = ['T', 'C', 'A', 'G']
CODONS = [''.join(p) for p in itertools.product(BASES, repeat=3)]
CODON_TO_IDX = {c: i for i, c in enumerate(CODONS)}

SGC_MAP = {
    'TTT': 'Phe', 'TTC': 'Phe', 'TTA': 'Leu', 'TTG': 'Leu',
    'TCT': 'Ser', 'TCC': 'Ser', 'TCA': 'Ser', 'TCG': 'Ser',
    'TAT': 'Tyr', 'TAC': 'Tyr', 'TAA': 'Stp', 'TAG': 'Stp',
    'TGT': 'Cys', 'TGC': 'Cys', 'TGA': 'Stp', 'TGG': 'Trp',
    'CTT': 'Leu', 'CTC': 'Leu', 'CTA': 'Leu', 'CTG': 'Leu',
    'CCT': 'Pro', 'CCC': 'Pro', 'CCA': 'Pro', 'CCG': 'Pro',
    'CAT': 'His', 'CAC': 'His', 'CAA': 'Gln', 'CAG': 'Gln',
    'CGT': 'Arg', 'CGC': 'Arg', 'CGA': 'Arg', 'CGG': 'Arg',
    'ATT': 'Ile', 'ATC': 'Ile', 'ATA': 'Ile', 'ATG': 'Met',
    'ACT': 'Thr', 'ACC': 'Thr', 'ACA': 'Thr', 'ACG': 'Thr',
    'AAT': 'Asn', 'AAC': 'Asn', 'AAA': 'Lys', 'AAG': 'Lys',
    'AGT': 'Ser', 'AGC': 'Ser', 'AGA': 'Arg', 'AGG': 'Arg',
    'GTT': 'Val', 'GTC': 'Val', 'GTA': 'Val', 'GTG': 'Val',
    'GCT': 'Ala', 'GCC': 'Ala', 'GCA': 'Ala', 'GCG': 'Ala',
    'GAT': 'Asp', 'GAC': 'Asp', 'GAA': 'Glu', 'GAG': 'Glu',
    'GGT': 'Gly', 'GGC': 'Gly', 'GGA': 'Gly', 'GGG': 'Gly'
}
LABELS = sorted(list(set(SGC_MAP.values())))
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}


def get_device_and_dtype(num_cpu_threads=16):
    torch.set_num_threads(num_cpu_threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # float32 can be 10-60x faster on GeForce RTX
    dtype = torch.float32 if device.type == 'cuda' else torch.float64
    return device, dtype


def build_neighborhood_tensor(mode='M1', device='cpu'):
    """
    Constructs the codon neighborhood tensor N(c) of shape (64, |N(c)|):
      - M1: errors restricted to the 3rd codon position (|N(c)| = 4, wobble-like)
      - M2: errors allowed at 1st or 2nd position (|N(c)| = 7)
      - M3: errors allowed at any of the 3 positions (|N(c)| = 10)
    """
    if mode == 'M1':
        mutable_positions = [2]
    elif mode == 'M2':
        mutable_positions = [0, 1]
    elif mode == 'M3':
        mutable_positions = [0, 1, 2]
    else:
        raise ValueError("Available modes: 'M1', 'M2', 'M3'")

    neighborhoods = []
    for c in CODONS:
        nbrs = {CODON_TO_IDX[c]}
        for pos in mutable_positions:
            for b in BASES:
                mutated = c[:pos] + b + c[pos + 1:]
                nbrs.add(CODON_TO_IDX[mutated])
        neighborhoods.append(sorted(list(nbrs)))
    return torch.tensor(neighborhoods, dtype=torch.long, device=device)


ADJ_FULL = build_neighborhood_tensor('M3', device='cpu').numpy()


@torch.no_grad()
def evaluate_population_forward_fast(pop, neighborhoods, n_samples=128):
    """
    Exact vectorized evaluation of stochastic fitness F(P) via a modified
    HMM Forward Algorithm across n_samples Monte Carlo draws.
    """
    pop_size = pop.shape[0]
    n_nbr = neighborhoods.shape[1]

    # Precompute neighborhood probability sums for every codon c and label l:
    # pop: (pop_size, 64, 21), neighborhoods: (64, n_nbr)
    # Gather along codon dimension -> (pop_size, 64, n_nbr, 21) -> sum over n_nbr -> (pop_size, 64, 21)
    nbr_probs = pop[:, neighborhoods, :].sum(dim=2)  # (pop_size, 64, 21)

    # P(c | l_i) = P(l_i | c) / sum_c P(l_i | c)
    col_sums = pop.sum(dim=1, keepdim=True).clamp(min=1e-30)
    probs_c_given_l = pop / col_sums

    probs_flat = probs_c_given_l.permute(0, 2, 1).reshape(pop_size * 21, 64)
    sampled_codons = torch.multinomial(probs_flat, num_samples=n_samples, replacement=True)
    sampled_codons = sampled_codons.view(pop_size, 21, n_samples)

    nbr_sums_t = nbr_probs.permute(0, 2, 1)
    sampled_S = torch.gather(nbr_sums_t, 2, sampled_codons)

    F_samples = torch.prod(sampled_S / float(n_nbr), dim=1)
    return F_samples.mean(dim=1)


@torch.no_grad()
def population_entropy(pop):
    """Total Shannon entropy H(P) summed across all 64 codons."""
    p_safe = pop.clamp(min=1e-30)
    return -(p_safe * torch.log(p_safe)).sum(dim=(1, 2))


def mlgp_metrics_np(P_np):
    """
    Computes Maximum Likelihood Graph Partition (MLGP) metrics:
      - Number of active labels
      - Average coding strength (Psi)
      - Average graph conductance (Phi)
      - Distribution of cluster (block) sizes
    """
    assignments = np.argmax(P_np, axis=1)
    unique_labels = np.unique(assignments)

    conductances, strengths, block_sizes = [], [], {}
    for l in unique_labels:
        S = np.where(assignments == l)[0]
        k = len(S)
        block_sizes[k] = block_sizes.get(k, 0) + 1
        strengths.append(np.mean(P_np[S, l]))

        vol_S = 9 * k
        S_set = set(S)
        cross_edges = sum(1 for u in S for v in ADJ_FULL[u] if v != u and v not in S_set)
        conductances.append(cross_edges / vol_S)

    return (
        len(unique_labels),
        float(np.mean(strengths)),
        float(np.mean(conductances)),
        dict(sorted(block_sizes.items()))
    )


def get_sgc_reference():
    """Constructs the Standard Genetic Code (SGC) matrix and computes its metrics."""
    P_sgc = np.zeros((64, 21), dtype=np.float64)
    for c_idx, c in enumerate(CODONS):
        P_sgc[c_idx, LABEL_TO_IDX[SGC_MAP[c]]] = 1.0
    n_labels, psi, phi, blocks = mlgp_metrics_np(P_sgc)
    return {
        'mode': 'SGC',
        'best_matrix': P_sgc,
        'entropy': 0.0,
        'Psi': psi,
        'Phi': phi,
        'blocks': blocks
    }


def sort_matrix_by_mlgp_clusters(P_np):
    """
    Reorders columns (labels) by MLGP cluster size (descending) and rows (codons)
    by their assigned MLGP cluster so that codon blocks align along the diagonal.
    """
    assignments = np.argmax(P_np, axis=1)
    cluster_sizes = [np.sum(assignments == l) for l in range(21)]

    col_order = sorted(range(21), key=lambda l: (-cluster_sizes[l], LABELS[l]))
    col_rank = {orig_col: rank for rank, orig_col in enumerate(col_order)}

    row_order = sorted(
        range(64),
        key=lambda r: (col_rank[assignments[r]], -P_np[r, assignments[r]], r)
    )

    sorted_mat = P_np[np.ix_(row_order, col_order)]
    sorted_codons = [CODONS[r] for r in row_order]
    sorted_labels = [LABELS[c] for c in col_order]
    return sorted_mat, sorted_codons, sorted_labels


@torch.no_grad()
def run_evolution_torch(
    mode='M1',
    pop_size=1000,
    generations=35000,
    n_samples=128,
    crossover_rate=0.50,
    mutation_rate=0.25,
    rows_per_mutation=3,
    mutation_sigma=0.20,
    tournament_size=3,
    log_interval=700,
    seed=42,
    device=None,
    dtype=torch.float64
):
    if device is None:
        device, dtype = get_device_and_dtype()

    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    neighborhoods = build_neighborhood_tensor(mode, device=device)

    pop = torch.rand((pop_size, 64, 21), dtype=dtype, device=device)
    pop /= pop.sum(dim=2, keepdim=True)
    initial_example = pop[0].cpu().numpy().copy()

    entropy_curve = []
    t0 = time.time()

    for gen in range(generations):
        fitness = evaluate_population_forward_fast(pop, neighborhoods, n_samples=n_samples)

        if gen % log_interval == 0 or gen == generations - 1:
            mean_h = population_entropy(pop).mean().item()
            entropy_curve.append((gen, mean_h))

        # 1. Elitism
        best_idx = torch.argmax(fitness)
        elite = pop[best_idx].clone()

        # 2. Tournament Selection
        candidates = torch.randint(0, pop_size, (pop_size, tournament_size), device=device)
        cand_fitness = fitness[candidates]
        winners = candidates[torch.arange(pop_size, device=device), torch.argmax(cand_fitness, dim=1)]
        pop = pop[winners]

        # 3. Uniform Row-Wise Crossover
        n_pairs = pop_size // 2
        cross_mask = torch.rand((n_pairs, 1, 1), device=device) < crossover_rate
        row_swap_mask = (torch.rand((n_pairs, 64, 1), device=device) < 0.5) & cross_mask

        parents_a = pop[0:2 * n_pairs:2]
        parents_b = pop[1:2 * n_pairs:2]
        children_a = torch.where(row_swap_mask, parents_b, parents_a)
        children_b = torch.where(row_swap_mask, parents_a, parents_b)
        pop[0:2 * n_pairs:2] = children_a
        pop[1:2 * n_pairs:2] = children_b

        # 4. Multi-Row Gaussian Perturbation + Renormalization
        mut_mask = torch.rand(pop_size, device=device) < mutation_rate
        num_mut = int(mut_mask.sum().item())
        if num_mut > 0:
            mut_indices = torch.where(mut_mask)[0].repeat_interleave(rows_per_mutation)
            row_indices = torch.randint(0, 64, (num_mut * rows_per_mutation,), device=device)
            noise = torch.randn((num_mut * rows_per_mutation, 21), dtype=dtype, device=device) * mutation_sigma

            rows = (pop[mut_indices, row_indices, :] + noise).clamp(min=0.0)
            row_sums = rows.sum(dim=1, keepdim=True)
            zero_rows = (row_sums == 0).squeeze(1)
            if zero_rows.any():
                rows[zero_rows] = 1.0 / 21.0
                row_sums = rows.sum(dim=1, keepdim=True)
            pop[mut_indices, row_indices, :] = rows / row_sums

        pop[0] = elite

    elapsed = time.time() - t0
    final_fit = evaluate_population_forward_fast(pop, neighborhoods, n_samples=512)
    best_code = pop[torch.argmax(final_fit)].cpu().numpy()
    n_labels, psi, phi, blocks = mlgp_metrics_np(best_code)
    final_ent = float(population_entropy(pop[torch.argmax(final_fit)].unsqueeze(0)).item())

    print(
        f"[{mode}] Time: {elapsed:.1f}s | Entropy: {final_ent:.2f} | Active labels: {n_labels}/21 | "
        f"Psi: {psi:.4f} | Phi: {phi:.4f} | Block sizes: {blocks}"
    )

    return {
        'mode': mode,
        'initial_matrix': initial_example,
        'best_matrix': best_code,
        'entropy_curve': entropy_curve,
        'entropy': final_ent,
        'Psi': psi,
        'Phi': phi,
        'blocks': blocks
    }
