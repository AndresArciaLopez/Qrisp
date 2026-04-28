"""
********************************************************************************
* Copyright (c) 2024 the Qrisp authors
*
* This program and the accompanying materials are made available under the
* terms of the Eclipse Public License 2.0 which is available at
* http://www.eclipse.org/legal/epl-2.0.
*
* This Source Code may also be made available under the following Secondary
* Licenses when the conditions for such availability set forth in the Eclipse
* Public License, v. 2.0 are satisfied: GNU General Public License, version 2
* with the GNU Classpath Exception which is
* available at https://www.gnu.org/software/classpath/license.html.
*
* SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
********************************************************************************
"""

import matplotlib.pyplot as plt
from qrisp import QuantumVariable, QuantumFloat 
from qrisp.algorithms.cgd import cgd
from qrisp.core.quantum_array import QuantumArray
from qrisp.operators import X, Y, Z
from qrisp.algorithms.vqe.problems.heisenberg import create_heisenberg_init_function
from qrisp.algorithms.qite import QITE
import networkx as nx
import numpy as np
import sympy as sp

def test_cgd_heisenberg():

    # Create a graph
    N = 4
    G = nx.Graph()
    G.add_edges_from([(k,k+1) for k in range(N-1)]) 

    def create_heisenberg_hamiltonian(G):
        H = sum(X(i)*X(j)+Y(i)*Y(j)+Z(i)*Z(j) for (i,j) in G.edges())
        return H

    H = create_heisenberg_hamiltonian(G)
    E_tar = H.ground_state_energy()

    M = nx.maximal_matching(G)
    U_0 = create_heisenberg_init_function(M)

    qv = QuantumVariable(N)
    U_0(qv)
    E_0 = H.get_measurement(qv)

    def exp_H(qv, t):
        H.trotterization(method='commuting')(qv,t,5)
    
    steps = 2
    M_values = np.linspace(0, 0.4, 10)
    G_values = np.linspace(0, 1, 10)

    mu = sp.Symbol('mu')
    gamma = sp.Symbol('gamma')

    optimal_M= [mu]
    optimal_G = [gamma]
    optimal_energies = [E_0]

    # Perform 1 step of QITE
    qv1 = QuantumVariable(N)

    cgd(qv1, U_0, exp_H, optimal_M, optimal_G[0], 1)
    qc = qv1.qs.compile()

    # Find optimal evolution time 
    energies = [H.get_measurement(qv1,subs_dic={mu:m_},precompiled_qc=qc,diagonalisation_method='commuting') for m_ in M_values]
    print("THIS IS MIN ENERGY AFTER QITE:", np.min(energies))
    index = np.argmin(energies)
    M_min = M_values[index]

    optimal_M.insert(-1,M_min)
    optimal_energies.append(energies[index])

    # Perform 1 step of CGD
    qv1 = QuantumVariable(N)

    cgd(qv1, U_0, exp_H, optimal_M, optimal_G[0], 2)

    qc = qv1.qs.compile()

    # Find optimal evolution time 
    energies = np.array([[H.get_measurement(qv1,subs_dic={mu:m_, gamma:g_},precompiled_qc=qc,diagonalisation_method='commuting') for m_ in M_values] for g_ in G_values])
    print("THIS IS MIN ENERGY AFTER CGD:", np.min(energies))

    index = np.unravel_index(np.argmin(energies), energies.shape)
    M_min = M_values[index[1]]
    G_min = G_values[index[0]]

    optimal_M.insert(-1,M_min)
    optimal_G.insert(-1,G_min)
    optimal_energies.append(energies[index])

    print("THESE ARE THE OPTIMAL ENERGIES:", optimal_energies)
    print("THESE ARE THE OPTIMAL M:", optimal_M)
    print("THESE ARE THE OPTIMAL G:", optimal_G)


    plt.xlabel('Steps', fontsize=15, color='#444444')
    plt.ylabel('Energy', fontsize=15, color='#444444')
    plt.axhline(y=H.ground_state_energy(), color='#6929C4', linestyle='--', linewidth=2, label='Exact energy')
    plt.plot(optimal_energies, c='#20306f', marker="o", linestyle='solid', linewidth=3, zorder=3, label='DB-QITE')
    plt.legend(fontsize=12, labelcolor='linecolor')
    plt.tick_params(axis='both', labelsize=12)
    plt.grid()
    plt.show()
    
    assert np.abs(E_tar-optimal_energies[-1]) < 1e-1