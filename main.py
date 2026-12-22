import torch
from src.model import get_device_and_dtype, get_sgc_reference, run_evolution_torch
from src.visualization import export_codon_tables_to_csv, plot_all_results


def main():
    device, dtype = get_device_and_dtype(num_cpu_threads=16)
    print(f"Running on device: {device} | Precision: {dtype} | CPU threads: {torch.get_num_threads()}\n")

    sgc_reference = get_sgc_reference()
    print(
        f"[SGC] Entropy: {sgc_reference['entropy']:.2f} | Psi: {sgc_reference['Psi']:.4f} | "
        f"Phi: {sgc_reference['Phi']:.4f} | Block sizes: {sgc_reference['blocks']}\n"
    )

    results = {}
    for mode in ['M1', 'M2', 'M3']:
        results[mode] = run_evolution_torch(
            mode=mode,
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
            device=device,
            dtype=dtype
        )

    plot_all_results(results, sgc_reference, save_prefix='genetic_code')
    export_codon_tables_to_csv(results, save_prefix='genetic_code')


if __name__ == '__main__':
    main()