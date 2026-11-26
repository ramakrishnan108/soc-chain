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