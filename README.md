**Official CERN Zenodo DOI:** [10.5281/zenodo.24756352](https://doi.org)
# Project Dynamic Protection — Open-Source Floquet Coherence Toy Model

An open-source, dimensionless computational physics prototype exploring how periodic electromagnetic modulation (Floquet driving) and spatial potential gradients can suppress decoherence and stabilize open quantum systems in noisy, non-equilibrium environments.

> **Scope:** This public repository covers Phase 1 only: general, dimensionless open-quantum-system numerical benchmarks and educational toy models (compatible with Python /JAX / QuTiP workflows), released under the MIT license. Physical reactor engineering, chemical process design, and lab testing are outside this repository and are not part of this Giveth fundraiser.
## Benchmark Result (`t = 60 T₀`)
![Benchmark Plot](dynamic_protection_poc.png)
## Resonance Sweep 
![Resonance_Sweep](resonance_sweep_poc.png)
## Many-Body Nucleon Scaling
![Many-Body Nucleon Scaling](nucleon_scaling_poc.png)
## Key Features (Phase 1 Prototype)
- **Dimensionless Lindblad Master Equation Solver:** Evaluates coherence lifetime ($\rho_{01}$) under thermal dephasing and relaxation noise.
- **Floquet Periodic Driving Comparison:** Compares unmodulated decay vs. resonant dynamic stabilization.
- **Reproducible Benchmarks:** Lightweight Python implementation designed to scale to GPU-accelerated JAX tensors.

## Links
- **Research Updates (X):** [@hamilt_onian] : https://x.com/hamilt_onian
- **Crowdfunding & Roadmap:** [Giveth Project Page] : https://giveth.io/project/dynamic-protection-quantum-co2-decomposition-poc
