# From atoms to operation: an error budget for a solid oxide cell model

P Ramakrishnan · working report, 2026-11-26 · repository `soc-chain`

**Summary.** One chain of models is run from atomistic energetics to a controller for a hydrogen-fed solid oxide cell at 1073 K. At each link a cheap model is compared with a detailed one, and the difference is expressed as a change in cell voltage. The largest term is "Electrode kinetics: BV with one constant i0 vs elementary" (up to 178 mV). The smallest is "Reduced model: neural surrogate vs full model (RMSE)" (up to 1.2 mV). A Kalman filter that sees only voltage and temperature recovers a hidden rise in anode tortuosity within 0.04. With this soft sensor, model predictive control spends 0 s below the hydrogen limit at the reaction zone, against 255 s for the same controller without it and 580 s for PI control.

**Read this first.** The mechanism file used for the elementary kinetics (Cantera `sofc.yaml`) carries example rate constants, the 3-D structure is synthetic, and no experimental curve is used. The numbers show that the chain runs and what it can rank. They are not yet statements about a real cell.

## 1. The chain and its error budget

![fig7_budget](results/error_budget/fig7_budget.png)

| link                   | cheap vs detailed                                      | 0.2 A/cm2 [mV] | 0.5 A/cm2 [mV] | 0.8 A/cm2 [mV] |
|------------------------|--------------------------------------------------------|----------------|----------------|----------------|
| 2 Electrode kinetics   | BV with one constant i0 vs elementary                  | 74.4           | 139.3          | 178.4          |
| 1 Atomistic energetics | ±0.20 eV on adsorbed H                                 | 24.0           | 51.4           | 67.9           |
| 4 Cell scale           | well-mixed channel vs along-channel model              | 45.7           | 43.4           | 42.6           |
| 3 Pore scale           | Bruggeman tortuosity vs pore-scale solver              | 5.6            | 13.0           | 21.5           |
| 4 Cell scale           | Fick law vs dusty-gas model                            | 2.2            | 4.1            | 7.6            |
| 2 Electrode kinetics   | Marcus–Hush–Chidsey (λ = 1 eV) vs BV                   | 0.1            | 0.9            | 3.1            |
| 2 Electrode kinetics   | BV with gas dependence (fitted on set A) vs elementary | 0.4            | 1.1            | 2.2            |
| 5 Reduced model        | neural surrogate vs full model (RMSE)                  | 1.2            | 1.2            | 1.2            |
| 4 Cell scale           | 1-D model vs 3-D CFD (OpenFOAM)                        | not run        | not run        | not run        |
| 1 Atomistic energetics | ML potential vs DFT for O and CO                       | not run        | not run        | not run        |
| 6 Controller           | embedded board, real stack                             | not run        | not run        | not run        |

Conditions: 1073 K, fuel utilisation 0.70, anode 1 mm thick. Each row is the absolute change in cell voltage.

## 2. Atomistic energetics

![fig1_adsorption](results/atoms/fig1_adsorption.png)

| species | EMT [eV] | MACE-MP-0 [eV] | reference [eV] |
|---------|----------|----------------|----------------|
| H       | -0.54    | -0.59          | not given      |
| O       | -0.42    | 2.28           | not given      |
| CO      | -0.61    | -0.51          | not given      |

Adsorption energies on a Ni(111) slab (3×3×4 atoms). Uncertainty carried forward on adsorbed hydrogen: 0.20 eV (assumed: typical error of computed adsorption energies (arXiv:1801.10560)).

- MACE-MP-0 values for O and CO on Ni are not reliable (O comes out unbound). Likely cause: its training data (Materials Project) use GGA+U for nickel-oxygen compounds, so Ni-O energies do not match metallic Ni. The H value is not affected. For O and CO use a potential trained on surface data (for example the OC20 family).

## 3. Electrode kinetics

![fig2_kinetics](results/kinetics/fig2_kinetics.png)

| Butler–Volmer model                   | tested on        | largest error in anode overpotential [mV] |
|---------------------------------------|------------------|-------------------------------------------|
| one constant i0                       | set A (fitted)   | 90                                        |
| one constant i0                       | set B (not seen) | 180                                       |
| i0 with gas dependence, fitted on A   | set A (fitted)   | 1                                         |
| i0 with gas dependence, fitted on A   | set B (not seen) | 3                                         |
| i0 with gas dependence, fitted on all | set B            | 1                                         |

- Butler–Volmer fitted on hydrogen-rich gas (set A) and tested on steam-rich gas (set B): error up to 180 mV with one constant exchange current, and up to 3 mV when the exchange current depends on gas composition.
- Shifting the enthalpy of adsorbed hydrogen by ±0.20 eV moves the anode overpotential by up to 68 mV at 0.8 A/cm².
- Marcus–Hush–Chidsey against Butler–Volmer at 1073 K: 3.1 mV at 0.8 A/cm² for a reorganisation energy of 1 eV. The two laws separate at large overpotential and low temperature (figure, middle).
- Check: the equilibrium potential follows the Nernst slope (-0.1607 V computed, -0.1607 V expected).

## 4. Pore scale

![fig3_pore](results/pore_scale/fig3_pore.png)

| case                              | D_eff/D0 | expected         |
|-----------------------------------|----------|------------------|
| open box, finite volume           | 1.0000   | 1 (exact)        |
| open box, lattice-Boltzmann       | 1.0000   | 1 (exact)        |
| 32^3 structure, finite volume     | 0.1056   | cross-check      |
| 32^3 structure, lattice-Boltzmann | 0.1056   | difference 0.0 % |

Structure: synthetic, 64^3 voxels of 50 nm. Connected porosity 0.292, tortuosity factor 4.24, Bruggeman value 1.85, mean pore radius 0.29 µm. The lattice-Boltzmann run took 19750 steps.

## 5. Cell scale

![fig4_cell](results/cell/fig4_cell.png)

| cheap model minus detailed model, cell voltage [mV] | 0.2 A/cm2 | 0.5 A/cm2 | 0.8 A/cm2 |
|-----------------------------------------------------|-----------|-----------|-----------|
| transport closure (Fick vs DGM)                     | +2.2      | +4.1      | +7.6      |
| microstructure (Bruggeman vs pore scale)            | +5.6      | +13.0     | +21.5     |
| kinetics (BV fitted on set A vs elementary)         | +0.4      | +1.1      | +2.2      |
| kinetics (BV, one constant i0 vs elementary)        | -74.4     | -139.3    | -178.4    |
| channel (well-mixed vs along-channel)               | -45.7     | -43.4     | -42.6     |

The along-channel model (20 segments, one voltage) stands in for a 3-D CFD model, which is not run here.

## 6. Reduced model and estimator

![fig5_estimator](results/soft_sensor/fig5_estimator.png)

| quantity                                   | value              |
|--------------------------------------------|--------------------|
| surrogate voltage error (unseen points)    | 1.2 mV             |
| surrogate TPB fraction error               | 0.0008             |
| time per call, full model / surrogate      | 0.14 ms / 0.014 ms |
| estimate of channel H2 fraction, RMSE      | 0.000              |
| estimate of TPB H2 fraction, RMSE          | 0.004              |
| estimate of degradation factor, RMSE       | 0.040              |
| inside own ±3σ band (channel fraction / θ) | 100 % / 100 %      |

The neural network replaces the dusty-gas and kinetics calculation inside the two balances. It was trained on 30000 points of the full model.

## 7. Controller

![fig6_control](results/control/fig6_control.png)

| 900 s closed loop               | PI + fixed Uf | MPC, nominal model | MPC + soft sensor |
|---------------------------------|---------------|--------------------|-------------------|
| tracking RMSE [W]               | 5.53          | 2.11               | 1.72              |
| max. temperature [K]            | 1097.5        | 1100.1             | 1100.2            |
| time above 1100 K [s]           | 0             | 0                  | 0                 |
| min. H2 fraction at TPB [-]     | 0.042         | 0.046              | 0.108             |
| time below the TPB limit [s]    | 580           | 255                | 0                 |
| electrical efficiency (LHV) [%] | 38.4          | 34.3               | 32.6              |
| controller time per step [ms]   | 0.2           | 162.1              | 205.6             |

Largest safe steady power: 50.2 W healthy, 49.1 W degraded. One predictive-control step takes 4.03 s with the full model as predictor and 0.10 s with the surrogate, on this CPU (x86_64); the sampling time is 5 s. This is a timing on a general CPU, not a test on an embedded board.

## 8. What is simplified, and what to replace next

| Link | Used now | Replace with |
|---|---|---|
| Energetics | EMT and MACE-MP-0, no reference table | A potential trained on surface data, DFT spot checks, a reference table in `data/adsorption_reference.csv` |
| Kinetics | Cantera example mechanism `sofc.yaml` | A published Ni–YSZ mechanism file (`02_kinetics.py --mechanism`); digitised pattern-electrode data |
| Pore scale | Synthetic structure | Tomography volume in `data/structure.npy` |
| Cell scale | 1-D anode, along-channel model, binary H2/H2O | MBFM-uf closure registered in `CLOSURES`; OpenFOAM model; `data/polarisation.csv` |
| Estimator | Extended Kalman filter | Moving-horizon estimation |
| Controller | Timing on a general CPU | Embedded board, then a single cell |

## 9. Run record

Computing time per step [s]: atoms 49, kinetics 1, pore_scale 61, cell 3, soft_sensor 23, control 76.
