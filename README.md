# Deep Energy Method for 3D Coupled Electromechanics

[![CI](https://github.com/Mrunmay-0615/deep-energy-electromechanics/actions/workflows/ci.yml/badge.svg)](https://github.com/Mrunmay-0615/deep-energy-electromechanics/actions/workflows/ci.yml)

PyTorch package implementing the Deep Energy Method (DEM) for 3D finite-deformation coupled electromechanics in dielectric elastomers.

We solve for the 3D displacement field $\mathbf{u}(\mathbf{X})$ and electric potential $\phi(\mathbf{X})$ on a reference domain $B_0 \subset \mathbb{R}^3$ via the saddle-point variational principle:

$$
\min_{\theta} \max_{\varphi} \; \Pi(\mathbf{u}_{\theta}, \phi_{\varphi}) = \int_{B_{0}} \left[\psi_{\mathrm{mech}}(\mathbf{F}) - \frac{1}{2}\epsilon J \Vert \mathbf{F}^{-T}\mathbf{E} \Vert^{2}\right] dV - \int_{B_{0}} \mathbf{f}_{b} \cdot \mathbf{u} \, dV
$$

where $\mathbf{F} = \mathbf{I} + \nabla_{\mathbf{X}} \mathbf{u}$, $J = \det \mathbf{F}$, and $\mathbf{E} = -\nabla_{\mathbf{X}}\phi$.

## Features

- **Hard-constraint trial functions:** Exact Dirichlet and symmetry boundary conditions via $`\mathbf{u}(\mathbf{X}) = A_u(\mathbf{X}) + B_u(\mathbf{X}) \odot \mathbf{N}_u(\mathbf{X}; \theta)`$ and $`\phi(\mathbf{X}) = A_\phi(\mathbf{X}) + B_\phi(\mathbf{X}) N_\phi(\mathbf{X}; \varphi)`$.
- **Constitutive models:** Neo-Hookean, Gent, Mooney-Rivlin, Anisotropic Rivlin (fiber-reinforced), and Arruda–Boyce, with First Piola-Kirchhoff, Cauchy, and Von Mises stress post-processing.
- **3D geometries & quadrature:** Cuboids, cylinders/hollow tubes, spherical shells, transfinite-mapped perforated plates, and semi-cylindrical shells integrated with 3D Gauss-Legendre (`gauss2`, `gauss3`), Simpson, and trapezoidal rules in Cartesian coordinates.
- **Solvers & verification:** SGDA-Adam, Alternating Adam, Hybrid Adam + Strong-Wolfe L-BFGS, Saddle-Point L-BFGS (`lbfgs_flip`), full-memory `scipy` BFGS with bulk-modulus warm-up (`kappa_warmup`), a damped Newton-Raphson 3D Q2-SRI FEM verifier, and a voltage-conditioned Parametric DEM surrogate.

---

## Benchmarks & Visualizations

### 1. Analytical & Parametric Surrogate Benchmarks

| Benchmark | Model | Reference | $`L_2`$ Rel. Error | Sweep Time |
| :--- | :--- | :--- | :---: | :---: |
| Uniform DE Cube ($`I_m = 3`$) | Gent | Henann (2013) / Kadapa (2020) | 0.26% | 4.04 s (10 voltages) |
| Uniform DE Cube ($`I_m = 4`$) | Gent | Henann (2013) / Kadapa (2020) | 0.63% | 12.64 s (10 voltages) |
| Uniform DE Cube ($`I_m = 5`$) | Gent | Henann (2013) / Kadapa (2020) | 0.56% | 3.34 s (10 voltages) |
| Pull-In Instability Slab | Neo-Hookean | Joglekar (2014, *ASME JAM*) | 0.37% | 4.80 s (15 voltages) |
| Parametric DEM ($`I_m = 4`$) | Gent (single model) | Henann (2013) | 1.33% | 2.34 ms (25 voltages) |

<p align="center">
  <img src="assets/uniform_cube_validation.png" width="48%" alt="Uniform Gent DE Cube Verification"/>
  <img src="assets/pull_in_instability.png" width="48%" alt="Pull-In Instability Verification"/>
</p>

<p align="center">
  <img src="assets/uniform_cube_deformed_3d.png" width="48%" alt="Deformed DE Cube 3D"/>
  <img src="assets/parametric_dem.png" width="48%" alt="Parametric DEM Surrogate"/>
</p>

### 2. Full-Field 3D Verification

| Geometry | Model | Reference | Accuracy |
| :--- | :--- | :--- | :--- |
| Uniform DE Cube ($`I_m = 4`$, $`V = 1.0`$ kV) | Gent | Analytical | 0.35% full-field 3D $`L_2`$ (3,375 pts, MAE `0.0018 mm`), stretch err 0.024% |
| Hollow Cylindrical Tube ($`V = 0.055`$) | Neo-Hookean | Thin-Wall Analytical | $`\lambda_z = 1.0859`$ vs. `1.0742` (1.09% diff) |
| Spherical DE Shell ($`V = 0.055`$) | Neo-Hookean | Thin-Wall Analytical | $`\lambda = 1.0778`$ vs. `1.0742` (0.34% diff) |
| Perforated Plate with Hole ($`V = 1.5`$ kV) | Neo-Hookean | Newton Q2-SRI FEM (351 nodes) | 0.70% full-field 3D $`L_2`$ (MAE `0.0018 mm`), energy err 0.033%, SCF = 3.71x |
| Bilayer Cantilever ($`20\times 4\times 1`$ mm, $`V = 3.2`$ kV) | Neo-Hookean | Newton Q2-SRI FEM (425 nodes) & Lee et al. (2024) Fig. C.19 (`-10.63 mm`) | Tip $`u_z = -10.75`$ mm vs. FEM `-10.45 mm`, 4.26% full-field $`L_2`$, energy err 0.012% |
| Anisotropic Bilayer ($`\theta = 30^\circ`$, $`V = 3.2`$ kV) | Anisotropic Rivlin | Newton Q2-SRI FEM (425 nodes) | 7.66% full-field 3D $`L_2`$ (MAE `0.16 mm`), energy err 0.023% |

<p align="center">
  <img src="assets/hollow_tube_3d.png" width="48%" alt="Hollow DE Cylindrical Tube"/>
  <img src="assets/spherical_shell_3d.png" width="48%" alt="Spherical DE Shell Cutaway"/>
</p>

<p align="center">
  <img src="assets/plate_with_hole_3d.png" width="48%" alt="Perforated DE Plate Von Mises Stress"/>
  <img src="assets/bilayer_bending_3d.png" width="48%" alt="Bilayer Bending"/>
</p>

### 3. Anisotropic Morphing & Buckling (Lee et al., 2024)

| Benchmark | Model & Domain | Key Result | Reference |
| :--- | :--- | :--- | :--- |
| Anisotropic Bi-Layer Beam | Anisotropic Rivlin ($`\mu = 3\times 10^4`$ Pa, $`\xi_1 = 2`$), $`20\times 5\times 1`$ mm, $`V = 8`$ kV | Tip $`u_y(20, 0, 0.5) = -0.4, 3.1, 5.9, 5.8`$ mm across $`\theta = 0^\circ, 15^\circ, 30^\circ, 45^\circ`$ | Lee et al. (2024) Fig. 8b (`0, 3.2, 4.8, 5.8 mm`) |
| Helical Anisotropic Thin Beam | Anisotropic Rivlin, $`90\times 10\times 1`$ mm, graded $`V = 4.5\text{–}8.5`$ kV | Open C-curl ($`\theta = 0^\circ`$, $`\max \Vert\mathbf{u}\Vert = 103.0`$ mm) to 3D helical ribbons ($`u_y = 23.5, 44.1, 38.9`$ mm) | Lee et al. (2024) Fig. 10 / Sharma & Joglekar (2019) |
| Circular Membrane Buckling | VHB 4910 Gent ($`\mu = 43`$ kPa, $`I_m = 115`$, $`\epsilon_r = 4.653`$), $`R = 30`$ mm, $`t = 1`$ mm | Out-of-plane buckling from `0.48 mm` (5 kV) to `12.36 mm` (20 kV) | Godaba et al. (2019) / Lee et al. (2024) Fig. 12a (`~12.0 mm` at 20 kV) |

<p align="center">
  <img src="assets/adem_anisotropic_bilayer.png" width="98%" alt="Anisotropic Bi-Layer Beam Studio and Heatmap"/>
</p>

<p align="center">
  <img src="assets/adem_helical_beam.png" width="98%" alt="Helical Anisotropic Thin Beam Studio and Heatmap"/>
</p>

<p align="center">
  <img src="assets/adem_membrane_buckling.png" width="76%" alt="Circular Membrane Buckling"/>
</p>

### 4. Optimizer, Architecture & Quadrature Ablations

Uniform Gent DE Cube ($`V = 0.8`$ kV, $`I_m = 4`$, $`\kappa/\mu = 10^4`$):

| Study | Variant | Rel. Stretch Error | Wall Time | Quad. Pts |
| :--- | :--- | :---: | :---: | :---: |
| Optimizer | SGDA-Adam + Cosine LR (400 ep) | 20.50% | 0.96 s | 216 |
| Optimizer | Alternating Adam (400 ep) | 17.93% | 1.87 s | 216 |
| Optimizer | Hybrid Adam + Strong-Wolfe L-BFGS | 1.39% | 1.08 s | 216 |
| Optimizer | Saddle-Point L-BFGS (`lbfgs_flip`) | 0.67% | 0.28 s | 216 |
| Arch / Quad | Dual MLP (Gauss-2) | 0.67% | 0.28 s | 216 |
| Arch / Quad | Shared Trunk (Gauss-2) | 0.12% | 0.25 s | 216 |
| Arch / Quad | Dual + Fourier Features (Gauss-2) | 2.82% | 0.35 s | 216 |
| Arch / Quad | Dual MLP (Trapezoidal) | 0.12% | 0.39 s | 729 |
| Arch / Quad | Dual MLP (Gauss-3) | 1.42% | 0.43 s | 729 |

<p align="center">
  <img src="assets/ablation_optimizers.png" width="49%" alt="Optimizer Ablation"/>
  <img src="assets/ablation_architecture_quadrature.png" width="49%" alt="Architecture & Quadrature Ablation"/>
</p>

---

## Project Structure

```text
src/dem_electromech/
  config.py            # Dataclass configs + YAML loader
  cli.py               # `dem-run` CLI entrypoint
  constitutive/        # Kinematics (F, C, J, E), hyperelastic energies, PK1/Cauchy/Von Mises stress
  geometry/            # 3D quadrature rules and Cartesian-mapped meshes
  models/              # Dual/Shared MLPs, Fourier features, hard-BC trial functions
  problems/            # Problem registry and analytical solutions
  solvers/             # Saddle-point DEM solvers, full-memory BFGS, Parametric DEM, Q2-SRI FEM
  visualization/       # 3D studio + heatmap renderers and benchmark plots
configs/               # YAML experiment configs
scripts/               # Reproducible benchmark and plotting scripts
tests/                 # 26 unit tests (pytest)
```

## Quickstart & Usage

```bash
pip install -e ".[dev]"

# Run a single problem via CLI or YAML config
dem-run --problem uniform_cube --voltage 0.8 --solver lbfgs_flip
dem-run --config configs/bilayer_bending.yaml
dem-run --config configs/helical_beam.yaml
dem-run --config configs/circular_membrane_buckling.yaml

# Reproduce benchmarks and figures (metrics saved in assets/*.json)
python scripts/run_experiments.py
python scripts/run_extended_geometries.py
python scripts/run_fem_benchmarks.py
python scripts/run_adem_benchmarks.py

# Run tests and linter
pytest -v
ruff check src tests scripts
```

## Authors & Acknowledgements

Built upon our B.Tech. thesis at **IIT Roorkee** (May 2024, supervised by **Prof. Manish M. Joglekar**): *Development of Deep Energy Method (DEM) for Finite Deformation Hyperelasticity in Coupled Electro-Mechanical Domain* — **Mrunmay Angaitkar** (primary codebase author and thesis implementation), **Ananya Vijay**, and **Pushkar Lanjewar**.

## References

1. V. M. Nguyen-Thanh, X. Zhuang, T. Rabczuk, *A deep energy method for finite deformation hyperelasticity*, Eur. J. Mech. A Solids 80 (2020) 103874.
2. C. Kadapa, M. Hossain, *A robust and computationally efficient finite element framework for coupled electromechanics*, CMAME 372 (2020) 113443.
3. D. L. Henann, S. A. Chester, K. Bertoldi, *Modeling of dielectric elastomers: Design of actuators and energy harvesting devices*, JMPS 61(10) (2013) 2047–2066.
4. M. M. Joglekar, *An Energy-Based Approach to Extract the Dynamic Instability Parameters of Dielectric Elastomer Actuators*, ASME J. Appl. Mech. 81(9) (2014) 091010.
5. A. K. Sharma, M. M. Joglekar, *A numerical framework for modeling anisotropic dielectric elastomers*, CMAME 344 (2019) 402–420.
6. H. Godaba, Z.-Q. Zhang, U. Gupta, C. C. Foo, J. Zhu, *Instabilities in dielectric elastomers: buckling, wrinkling, and crumpling*, Soft Matter 15(36) (2019) 7137–7144.
7. V. M. Nguyen-Thanh et al., *Parametric deep energy approach for elasticity accounting for strain gradient effects*, CMAME 386 (2021) 114096.
8. S.-W. Lee, C. Truong-Quoc, Y. Ro, D.-N. Kim, *Adversarial deep energy method for solving saddle point problems involving dielectric elastomers*, CMAME 421 (2024) 116825.
