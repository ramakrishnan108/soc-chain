# From atoms to operation: one model chain and its error budget for a solid oxide cell

All three thrusts of the research plan, joined in one chain. Working code, not a paper.

**Summary.** One chain of models is run from atomistic energetics to a controller for a hydrogen-fed solid oxide cell at 1073 K. At each link a cheap model is compared with a detailed one, and the difference is expressed as a change in cell voltage. The largest term is "Electrode kinetics: BV with one constant i0 vs elementary" (up to 178 mV). The smallest is "Reduced model: neural surrogate vs full model (RMSE)" (up to 1.2 mV). A Kalman filter that sees only voltage and temperature recovers a hidden rise in anode tortuosity within 0.04. With this soft sensor, model predictive control spends 0 s below the hydrogen limit at the reaction zone, against 255 s for the same controller without it and 580 s for PI control.

📄 **Report:** [`report.md`](report.md) · [`report.pdf`](report.pdf) · `report.html` (figures inside the file)

![main figure](results/error_budget/fig7_budget.png)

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

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # every step in order, then the report
```

Each step is a plain script and can also be run on its own, in order:

| Script | What it does | Time on a laptop CPU |
|---|---|---|
| `01_atoms.py` | adsorption on Ni(111): EMT and MACE-MP-0 | 2-3 min |
| `02_kinetics.py` | elementary kinetics (Cantera), Butler–Volmer out of sample, Marcus–Hush–Chidsey | about 1 min |
| `03_pore_scale.py` | finite-volume and lattice-Boltzmann diffusion on a 3-D structure | about 1 min |
| `04_cell.py` | transport closure, microstructure, kinetics and channel model at cell scale | under 1 min |
| `05_soft_sensor.py` | neural surrogate and extended Kalman filter | under 1 min |
| `06_control.py` | PI control, MPC with a nominal model, MPC with the soft sensor | about 1.5 min |
| `07_error_budget.py` | all links in one table and figure | seconds |
| `08_report.py` | report.md and report.html | seconds |

`python run_all.py --from N` starts at step N and keeps the earlier results; `--only N` runs one step.
Results are written to `results/<step>/` (`results.json`, `arrays.npz`, figures, `table.md`).

## Repository

```
NN_*.py          the steps, run in order
run_all.py       runs the steps
socmodels/       model code used by the steps (constants, transport, kinetics, elementary, porescale, atoms, cell, dynamics, surrogate, estimator, control, models, inputs, results, report)
results/         numbers, arrays, figures and tables of each step
report.md/.pdf   short report built from the results
data/            optional input files (see report.md, last section)
```

The `socmodels` folder is shared with the other repositories of this plan; each repository carries the modules it needs.

## Limits

See "What is simplified" at the end of `report.md`. In short: the kinetic mechanism is Cantera's example file, the 3-D structure is synthetic, and no experimental data are used. The numbers show that the methods run and what they can rank. They are not statements about a real cell. The predictive-control results can differ by a few seconds or millivolts between computers, because the optimiser amplifies round-off.

## Next steps

- A published Ni–YSZ mechanism, a tomography volume and experimental curves in place of the placeholders (see the last section of `report.md`).
- The 3-D OpenFOAM model as the detailed cell model.

## Related repositories

- [porous-electrode-transport](https://github.com/ramakrishnan108/porous-electrode-transport)
- [beyond-butler-volmer](https://github.com/ramakrishnan108/beyond-butler-volmer)
- [stack-soft-sensor](https://github.com/ramakrishnan108/stack-soft-sensor)
- [sofc-rnn-mpc](https://github.com/ramakrishnan108/sofc-rnn-mpc)

## Author

P Ramakrishnan — PhD (Chemical Engineering), NIT Rourkela. The implementation was developed with AI-assisted coding.

MIT License.
