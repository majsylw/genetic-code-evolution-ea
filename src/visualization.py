import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from .model import CODONS, LABELS, SGC_MAP, sort_matrix_by_mlgp_clusters


def plot_all_results(results_dict, sgc_ref, output_dir='results', save_prefix='genetic_code'):
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []

    # --- Plot 1: Canonical Order Heatmaps (Reproducing Fig. 6) ---
    fig, axes = plt.subplots(1, 4, figsize=(22, 11), sharey=True)
    panels = [
        ('Initial (Random)', results_dict['M1']['initial_matrix']),
        (f"Model M1 (Phi = {results_dict['M1']['Phi']:.4f})", results_dict['M1']['best_matrix']),
        (f"Model M2 (Phi = {results_dict['M2']['Phi']:.4f})", results_dict['M2']['best_matrix']),
        (f"Model M3 (Phi = {results_dict['M3']['Phi']:.4f})", results_dict['M3']['best_matrix']),
    ]

    for ax, (title, mat) in zip(axes, panels):
        im = ax.imshow(mat, aspect='auto', cmap='viridis', vmin=0.0, vmax=1.0, interpolation='nearest')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xticks(np.arange(21))
        ax.set_xticklabels(LABELS, rotation=90, fontsize=9)
        ax.set_xlabel('Amino Acids / Stop (21 labels)', fontsize=10)

    axes[0].set_yticks(np.arange(64))
    axes[0].set_yticklabels(CODONS, fontsize=8, family='monospace')
    axes[0].set_ylabel('64 Codons (Canonical Order)', fontsize=11)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Assignment Probability P(l | c)', fontsize=11)

    plt.suptitle(
        'Evolution of Genetic Code Structure — Canonical Order (Błażej et al., 2019, Fig. 6)',
        fontsize=14,
        fontweight='bold',
        y=0.96
    )
    plt.subplots_adjust(left=0.06, right=0.90, wspace=0.08)

    f1 = os.path.join(output_dir, f"{save_prefix}_heatmaps_canonical.png")
    plt.savefig(f1, dpi=300, bbox_inches='tight')
    plt.close(fig)
    saved_files.append(f1)

    # --- Plot 2: MLGP Cluster-Sorted Heatmaps (Diagonal Block Structure) ---
    fig_c, axes_c = plt.subplots(1, 3, figsize=(19, 11))
    for ax, mode in zip(axes_c, ['M1', 'M2', 'M3']):
        sorted_mat, sorted_codons, sorted_labels = sort_matrix_by_mlgp_clusters(
            results_dict[mode]['best_matrix']
        )
        im_c = ax.imshow(sorted_mat, aspect='auto', cmap='viridis', vmin=0.0, vmax=1.0, interpolation='nearest')
        ax.set_title(
            f"Model {mode} — MLGP Sorted\n(Phi = {results_dict[mode]['Phi']:.4f}, Psi = {results_dict[mode]['Psi']:.4f})",
            fontsize=11,
            fontweight='bold',
            pad=10
        )
        ax.set_xticks(np.arange(21))
        ax.set_xticklabels(sorted_labels, rotation=90, fontsize=9)
        ax.set_xlabel('Labels (Sorted by Cluster Size)', fontsize=10)
        ax.set_yticks(np.arange(64))
        ax.set_yticklabels(sorted_codons, fontsize=7.5, family='monospace')

    axes_c[0].set_ylabel('64 Codons (Grouped by Assigned MLGP Cluster)', fontsize=11)

    cbar_ax_c = fig_c.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar_c = fig_c.colorbar(im_c, cax=cbar_ax_c)
    cbar_c.set_label('Assignment Probability P(l | c)', fontsize=11)

    plt.suptitle(
        'Evolution of Genetic Code Structure — Sorted by MLGP Clusters',
        fontsize=14,
        fontweight='bold',
        y=0.96
    )
    plt.subplots_adjust(left=0.06, right=0.90, wspace=0.18)

    f2 = os.path.join(output_dir, f"{save_prefix}_heatmaps_clustered.png")
    plt.savefig(f2, dpi=300, bbox_inches='tight')
    plt.close(fig_c)
    saved_files.append(f2)

    # --- Plot 3: Entropy Convergence Curve (Reproducing Fig. 2) ---
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    colors = {'M1': '#1f77b4', 'M2': '#ff7f0e', 'M3': '#2ca02c'}
    for mode in ['M1', 'M2', 'M3']:
        curve = results_dict[mode]['entropy_curve']
        gens = [x[0] for x in curve]
        ents = [x[1] for x in curve]
        ax2.plot(
            gens,
            ents,
            label=f"Model {mode} (Final H = {results_dict[mode]['entropy']:.1f}, Phi = {results_dict[mode]['Phi']:.4f})",
            linewidth=2.2,
            color=colors[mode]
        )

    ax2.set_title(
        'Code Entropy Convergence H(P) During Simulation (Błażej et al., 2019, Fig. 2)',
        fontsize=12,
        fontweight='bold'
    )
    ax2.set_xlabel('Generation', fontsize=11)
    ax2.set_ylabel('Mean Code Entropy H(P)', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10)

    f3 = os.path.join(output_dir, f"{save_prefix}_entropy.png")
    plt.savefig(f3, dpi=300, bbox_inches='tight')
    plt.close(fig2)
    saved_files.append(f3)

    # --- Plot 4: Conductance Verification M1 < SGC < M2 < M3 (Reproducing Fig. 4) ---
    phi_m1 = results_dict['M1']['Phi']
    phi_sgc = sgc_ref['Phi']
    phi_m2 = results_dict['M2']['Phi']
    phi_m3 = results_dict['M3']['Phi']
    phi_min_theory = 0.7724

    is_exact_order = (phi_m1 < phi_sgc <= phi_m2 < phi_m3)
    status_text = (
        "VERIFIED: Phi(M1) < Phi(SGC) <= Phi(M2) < Phi(M3)"
        if is_exact_order
        else f"OBSERVED: M1={phi_m1:.4f}, SGC={phi_sgc:.4f}, M2={phi_m2:.4f}, M3={phi_m3:.4f}"
    )

    fig3, ax3 = plt.subplots(figsize=(9, 5.5))
    labels_bar = [
        'Model M1\n(3rd pos. wobble)',
        'Standard Genetic\nCode (SGC)',
        'Model M2\n(1st/2nd pos. error)',
        'Model M3\n(All pos. error)'
    ]
    values_bar = [phi_m1, phi_sgc, phi_m2, phi_m3]
    bar_colors = ['#1f77b4', '#4d4d4d', '#ff7f0e', '#2ca02c']

    bars = ax3.bar(labels_bar, values_bar, color=bar_colors, width=0.55, edgecolor='black', linewidth=1.1)

    ax3.axhline(
        phi_sgc, color='#4d4d4d', linestyle='--', linewidth=1.5,
        label=f'SGC Reference (Phi = {phi_sgc:.4f})'
    )
    ax3.axhline(
        phi_min_theory, color='#d62728', linestyle=':', linewidth=1.8,
        label=f'Theoretical Minimum (Phi = {phi_min_theory:.4f})'
    )

    for bar, val in zip(bars, values_bar):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.004,
            f"{val:.4f}",
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold'
        )

    ax3.set_ylim(0.72, max(values_bar) + 0.045)
    ax3.set_ylabel('Average Graph Conductance Phi(C) [Lower = More Robust]', fontsize=11)
    ax3.set_title(
        f"Robustness to Point Mutations: {status_text}\n(Błażej et al., 2019, Fig. 4 Comparison)",
        fontsize=11.5,
        fontweight='bold',
        pad=12
    )
    ax3.grid(axis='y', linestyle='--', alpha=0.4)
    ax3.legend(loc='upper left', fontsize=10)

    f4 = os.path.join(output_dir, f"{save_prefix}_conductance_comparison.png")
    plt.savefig(f4, dpi=300, bbox_inches='tight')
    plt.close(fig3)
    saved_files.append(f4)

    # --- Plot 5: Codon Block Size Distribution (Reproducing Fig. 5) ---
    all_sizes = sorted(list(set(
        list(sgc_ref['blocks'].keys()) +
        list(results_dict['M1']['blocks'].keys()) +
        list(results_dict['M2']['blocks'].keys()) +
        list(results_dict['M3']['blocks'].keys())
    )))

    fig4, ax4 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(all_sizes))
    width = 0.20

    models_order = [
        ('SGC (Standard)', sgc_ref['blocks'], '#4d4d4d'),
        ('Model M1', results_dict['M1']['blocks'], '#1f77b4'),
        ('Model M2', results_dict['M2']['blocks'], '#ff7f0e'),
        ('Model M3', results_dict['M3']['blocks'], '#2ca02c'),
    ]

    for idx, (m_label, b_dict, col) in enumerate(models_order):
        total_blocks = max(sum(b_dict.values()), 1)
        freqs = [100.0 * b_dict.get(sz, 0) / total_blocks for sz in all_sizes]
        ax4.bar(x + (idx - 1.5) * width, freqs, width=width, label=m_label, color=col, edgecolor='black', linewidth=0.7)

    ax4.set_xticks(x)
    ax4.set_xticklabels([f"{sz}-codon" for sz in all_sizes], fontsize=10)
    ax4.set_xlabel('MLGP Cluster (Block) Size', fontsize=11)
    ax4.set_ylabel('Percentage of Clusters (%)', fontsize=11)
    ax4.set_title(
        'Distribution of Codon Block Sizes Across Models (Błażej et al., 2019, Fig. 5)',
        fontsize=12,
        fontweight='bold'
    )
    ax4.grid(axis='y', linestyle='--', alpha=0.4)
    ax4.legend(fontsize=10)

    f5 = os.path.join(output_dir, f"{save_prefix}_block_sizes.png")
    plt.savefig(f5, dpi=300, bbox_inches='tight')
    plt.close(fig4)
    saved_files.append(f5)

    print("\n--- SUMMARY & ORDER CHECK ---")
    print(f"Phi(M1) = {phi_m1:.4f} | Phi(SGC) = {phi_sgc:.4f} | Phi(M2) = {phi_m2:.4f} | Phi(M3) = {phi_m3:.4f}")
    print(f"Hierarchy M1 < SGC <= M2 < M3 satisfied: {is_exact_order}")
    print("\nSaved plots:")
    for idx, path in enumerate(saved_files, 1):
        print(f"  {idx}. {os.path.abspath(path)}")


def export_codon_tables_to_csv(results_dict, output_dir='results', save_prefix='genetic_code'):
    """
    Exports:
      1. A 64-codon summary table comparing SGC against evolved M1, M2, and M3
         assignments (including top-1 and top-2 labels and probabilities).
      2. Full 64x21 probability matrices for M1, M2, and M3 in long/wide CSV format.
    """
    os.makedirs(output_dir, exist_ok=True)

    summary_csv = os.path.abspath(os.path.join(output_dir, f"{save_prefix}_codon_tables.csv"))
    matrices_csv = os.path.abspath(os.path.join(output_dir, f"{save_prefix}_full_matrices.csv"))

    # Summary comparison table (64 rows)
    header = [
        'Codon', 'Pos1', 'Pos2', 'Pos3', 'SGC_Label',
        'M1_Label', 'M1_Prob', 'M1_Second_Label', 'M1_Second_Prob',
        'M2_Label', 'M2_Prob', 'M2_Second_Label', 'M2_Second_Prob',
        'M3_Label', 'M3_Prob', 'M3_Second_Label', 'M3_Second_Prob'
    ]

    with open(summary_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for c_idx, codon in enumerate(CODONS):
            row = [codon, codon[0], codon[1], codon[2], SGC_MAP[codon]]
            for mode in ['M1', 'M2', 'M3']:
                probs = results_dict[mode]['best_matrix'][c_idx]
                top2_idx = np.argsort(probs)[::-1][:2]
                top1_lbl, top1_p = LABELS[top2_idx[0]], float(probs[top2_idx[0]])
                top2_lbl, top2_p = LABELS[top2_idx[1]], float(probs[top2_idx[1]])
                row.extend([top1_lbl, f"{top1_p:.6f}", top2_lbl, f"{top2_p:.6f}"])
            writer.writerow(row)

    # Full probability matrices (3 * 64 = 192 rows x 21 labels)
    full_header = ['Model', 'Codon', 'SGC_Label', 'Assigned_MLGP_Label'] + LABELS
    with open(matrices_csv, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(full_header)

        for mode in ['M1', 'M2', 'M3']:
            mat = results_dict[mode]['best_matrix']
            for c_idx, codon in enumerate(CODONS):
                probs = mat[c_idx]
                assigned = LABELS[int(np.argmax(probs))]
                row = [mode, codon, SGC_MAP[codon], assigned] + [f"{float(p):.8f}" for p in probs]
                writer.writerow(row)

    print(
        f"\nExported CSV files:\n"
        f"1. {summary_csv}\n"
        f"2. {matrices_csv}"
    )

