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

from qrisp import QuantumArray, mcp, conjugate, invert
from qrisp.algorithms.qite import QITE
from qrisp.core.quantum_variable import QuantumVariable
from qrisp.jasp import q_fori_loop, q_cond, check_for_tracing_mode
from jax import lax
import sympy as sp
import numpy as np
import jax.numpy as jnp


def cgd(qarg1, U_0, exp_H, M, Gamma, k, method="GC"):
    def U_0_conjugator(qarg1):
        with invert():
            U_0(qarg1)
    
    def conjugator(qarg1):
            with invert():
                cgd(qarg1, U_0, exp_H, M, Gamma, k-1, method=method)

    def reflection(qarg1, t_, n): # exp{it qarg_r} qarg_t

        if n == 1:
            with conjugate(conjugator)(qarg1):
                if isinstance(qarg1, QuantumArray):
                    qubits = sum([qv.reg for qv in qarg1.flatten()], [])
                    mcp(t_, qubits, ctrl_state=0, method="khattar")
                else:
                    mcp(t_, qarg1, ctrl_state=0, method="khattar")

        elif n == 0:
            with conjugate(U_0_conjugator)(qarg1):
                if isinstance(qarg1, QuantumArray):
                    qubits = sum([qv.reg for qv in qarg1.flatten()], [])
                    mcp(t_, qubits, ctrl_state=0, method="khattar")
                else:
                    mcp(t_, qarg1, ctrl_state=0, method="khattar")

    if k == 1:
        
        M_ = M[0]
        
        QITE(qarg1, U_0, exp_H, [M_], 1, method=method)
    
    elif k == 2:
        M_ = M[1]

        if method == "GC":
            
            print("THIS IS OPTIMAL M0", M[0])
            cgd(qarg1, U_0, exp_H, M, Gamma, 1, method=method)

            reflection(qarg1, -Gamma, 0)
            reflection(qarg1, -M_, 1)
            exp_H(qarg1, M_)
            reflection(qarg1, Gamma, 0)
            reflection(qarg1, M_, 1)
            exp_H(qarg1, -M_)