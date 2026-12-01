import oqupy
import numpy as np
import pickle
from oqupy import Chain_TC_LS, iTEBD_tempo
import matplotlib.pyplot as plt

sigma_x = np.array([[0,1],[1,0]])
sigma_z = np.array([[1,0],[0,-1]])

#Define parameters of spin-boson model

Omega = 1.0

H_s=0.5*Omega*sigma_x

#Define spectral density

omega_cutoff = 20
alpha = 0.3
s=1
J_prms=[alpha, s, omega_cutoff, 0]

#Numerical parameters

epsrel=10**(-5)
dt=0.001

#Chain cutoff

N=10

#Coupling operator

S=0.5*sigma_z

func=Chain_TC_LS.Chain_TC(S, dt, N, J_prms)
ranklist=func.compute_chain_f(epsrel, d=2)


with open(r'C:\Users\ajd31\OneDrive - University of St Andrews\Python Scripts Year 1\pickledata\single_dissipative_bond_dim.pickle', "wb") as f:
    pickle.dump(ranklist, f)