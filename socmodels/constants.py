"""Physical constants and the reference anode used throughout."""

F = 96485.33212  # Faraday constant [C/mol]
R = 8.314462618  # gas constant [J/(mol K)]
P0 = 101325.0  # operating pressure [Pa]
T0 = 1073.15  # reference temperature [K]

M_H2 = 2.016e-3  # molar mass of hydrogen [kg/mol]
M_H2O = 18.015e-3  # molar mass of steam [kg/mol]
MU_GAS = 3.5e-5  # viscosity of an H2/H2O mixture near 1073 K [Pa s]

LHV_H2 = 241.8e3  # lower heating value of hydrogen [J/mol]
E_TN = 1.287  # thermoneutral voltage of hydrogen oxidation near 1073 K [V]
TPB_LENGTH = 1.0e7  # triple-phase boundary length per electrode area [m/m2], Cantera example value

# Anode of the SOFC-RNN-MPC report: thickness [m], porosity, tortuosity factor, pore radius [m]
GEOM_REPORT = dict(L=1.0e-3, eps=0.30, tau=5.0, r=0.5e-6)
