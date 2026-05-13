"""
Dedicated-RAP: Dedicated Redundancy Allocation Problem
=======================================================
Computes system reliability for a traditional dedicated spare allocation
where each subsystem receives its own fixed set of redundant components
(no sharing across subsystems), and optimises the per-subsystem allocation
using a Hybrid Genetic Algorithm – Simulated Annealing (GA-SA).

This module serves as the **baseline** against which the Shared-RAP (S-RAP)
is benchmarked.  Under equal total resources, S-RAP is expected to achieve
higher reliability because pooled spares can assist any subsystem on demand,
whereas dedicated spares are locked to a single subsystem.

Reference
---------
Khayami et al., "S-RAP: A Shared Redundancy Allocation Framework for
Multi-Strategy Reliability Optimisation", manuscript (2024/2025).

System Model
------------
* N identical subsystems in series (system fails when any one subsystem fails).
* Each subsystem i (i = 1 … N) has its own dedicated pool of m(i) redundant
  components; no cross-subsystem pooling.
* Each subsystem is modelled as an independent 1-out-of-(1 + m(i)) system.
* The CTMC for each subsystem is identical in structure to the S-RAP CTMC,
  but with subsystem failure demand rate = λ (a single primary component,
  not N components).  Spares within the subsystem fail at rate λ (active)
  or 0 (cold-standby) until activated.
* Imperfect switching: standby-to-active transition succeeds with probability
  ρ (failure-on-demand model; switching is instantaneous).
* Resource constraints are applied globally across all subsystems combined.

Redundancy Strategies (per subsystem)
--------------------------------------
  s = 0 - Active  : all m(i) spares operate from t = 0 (each at rate λ).
  s = 1 - Standby : all m(i) spares in cold standby; activated on demand.
  s = 2 - Mixed   : a(i) active spares, b(i) = m(i)–a(i) cold-standby spares;
                    active spares used first; standby activated only after
                    all active spares are depleted.
  s = 3 - K-Mixed : a(i) active spares, b(i) = m(i)–a(i) cold-standby spares;
                    replenishment from standby attempted whenever an active
                    spare is lost (spontaneous failure or assignment).

CTMC State Indexing (per subsystem, identical to S-RAP but with N_sub = 1)
---------------------------------------------------------------------------
  Active  : n = number of failed components (0 … m(i): operational; m(i)+1: F).
            Size (m(i)+2) x (m(i)+2).

  Standby : n = number of spares already used (0 … m(i): operational; m(i)+1: F).
            Size (m(i)+2) x (m(i)+2).

  Mixed   : Only REACHABLE (k, j) pairs are states:
              Phase 1 - k = a(i), a(i)-1, ..., 0  with j = b(i) : n = (a(i)-k)
              Phase 2 - k = 0  with j = b(i)-1, ..., 0           : n = a(i)+(b(i)-j)
            Total transient states = m(i)+1; size (m(i)+2) x (m(i)+2).

  K-Mixed : ALL (k, j) combinations reachable (replenishment can restore pool).
            Column-major ordering: n(k, j) = (a(i)+1).(b(i)-j) + (a(i)-k).
            Total transient states S(i) = (a(i)+1).(b(i)+1);
            size (S(i)+1) x (S(i)+1).

Optimisation Encoding
---------------------
Each candidate solution is a list of N triplets:
  [ [m(1), s(1), a(1)],  [m(2), s(2), a(2)],  ...,  [m(N), s(N), a(N)] ]
where for each subsystem i:
  m(i) - number of dedicated spares            (integer >= 0)
  s(i) - strategy index in {0, 1, 2, 3}        (integer)
  a(i) - active spares (used only for s in {2,3}; strict 1 <= a(i) <= m(i)-1)

Fitness
-------
  System reliability R = prod R_i(t)   (series system)
  Fitness = R  -  M * sum max(0, resource_usage - limit)

Consistency with S-RAP (SRAP.py)
---------------------------------
The four per-subsystem CTMC reliability functions are direct reuses of those
in SRAP.py with the subsystem demand rate lambda instead of N*lambda
(i.e., N_sub = 1).  The SA and GA operators follow identical design patterns;
the key differences are the solution encoding (list of N triplets), the
fitness function (product of subsystem reliabilities), and the crossover
operator (subsystem-level single-point crossover).

Dependencies
------------
  numpy, scipy  (pip install numpy scipy)

Usage
-----
  python DedicatedRAP.py

  Edit SYSTEM_CONFIG, CONSTRAINTS, and BO_CONFIG below, then run.
  Set USE_BO = False in BO_CONFIG to skip tuning and use the hard-coded
  GA defaults directly.  When USE_BO = True, Bayesian Optimisation tunes
  pop_size, num_gens, cross_prob, and mut_prob before the final GA-SA run.
"""

# -- Standard library ----------------------------------------------------------
import math
import random
import time

# -- Third-party ---------------------------------------------------------------
import numpy as np
from scipy.linalg import expm          # matrix exponential for CTMC solution
from scipy.stats import norm           # Φ and φ for Expected Improvement (BO)


# =============================================================================
# Section 1 -- Per-Subsystem CTMC Reliability Functions
#
# Each function models a single subsystem with 1 primary component and m(i)
# dedicated redundant spares.  The subsystem demand rate is lambda (one
# primary component), unlike the S-RAP case where N primaries each fail at
# rate lambda.
#
# State indexing and transition rules are identical to SRAP.py; the only
# substitution is N_sub = 1 in all rate expressions.
# =============================================================================

def _solve_ctmc(Q: np.ndarray, P0: np.ndarray, t: float) -> np.ndarray:
    """
    Solve the Kolmogorov forward equation  dP/dt = P.Q  via matrix exponential.

    Parameters
    ----------
    Q  : (n x n) infinitesimal generator matrix (rows sum to 0).
    P0 : length-n initial probability vector.
    t  : mission time (t > 0).

    Returns
    -------
    Pt : length-n state-probability vector at time t.
    """
    return P0 @ expm(Q * t)


# -----------------------------------------------------------------------------
# 1.1  Active Strategy (per subsystem)
# -----------------------------------------------------------------------------

def reliability_active(m: int, lam: float, t: float) -> float:
    """
    Reliability of one subsystem under the Active strategy.

    The subsystem has 1 primary + m active dedicated spares, all operating
    from t = 0 at rate lambda.  System fails when all (1 + m) components have
    failed.  This is a 1-out-of-(1+m) active redundancy model.

    CTMC state indexing (Section 3.6, Active):
      n = number of failed components (0 ... m: operational; m+1: F).
      Total components M_sub = 1 + m.

    Transition rates:
      Q[n, n+1] = (M_sub - n).lambda   for n = 0 ... m-1
      Q[m, m+1] = lambda               (last component remaining; fail -> F)
      Q[n, n]   = -(M_sub - n).lambda  for n = 0 ... m

    Parameters
    ----------
    m   : number of dedicated active redundant spares (>= 0).
    lam : component failure rate (lambda).
    t   : mission time.

    Returns
    -------
    R(t) in [0, 1] : subsystem reliability at time t.
    """
    if t <= 0.0:
        return 1.0

    M_sub = 1 + m                         # 1 primary + m active spares

    if m == 0:
        return math.exp(-lam * t)         # single component; no spares

    size = m + 2                          # states 0 ... m plus absorbing F
    Q    = np.zeros((size, size))

    for n in range(m):                    # operational states 0 ... m-1
        rate        = (M_sub - n) * lam
        Q[n, n + 1] = rate
        Q[n, n]     = -rate

    # Last operational state: only 1 component remaining
    Q[m, m + 1] = lam
    Q[m, m]     = -lam

    P0    = np.zeros(size)
    P0[0] = 1.0                           # all M_sub components working at t=0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))      # sum over operational states 0...m


# -----------------------------------------------------------------------------
# 1.2  Standby Strategy (per subsystem)
# -----------------------------------------------------------------------------

def reliability_standby(m: int, lam: float, t: float, rho: float) -> float:
    """
    Reliability of one subsystem under the Standby strategy.

    The subsystem has 1 active primary (rate lambda) and m cold-standby
    dedicated spares (rate 0 until activated).  When the currently active
    component fails, demand rate = lambda (single primary), and one standby
    is switched in with success probability rho.

    CTMC state indexing (Section 3.6, Standby):
      n = number of spares already used (0 ... m: operational; m+1: F).

    Transition rates:
      Q[n, n+1]   = lambda.rho       for n = 0 ... m-1   (successful switch)
      Q[n, m+1]   = lambda.(1-rho)   for n = 0 ... m-1   (switch failure -> F)
      Q[m, m+1]   = lambda                               (no spares left; fail -> F)
      Q[n, n]     = -lambda          for n = 0 ... m

    Parameters
    ----------
    m   : number of cold-standby dedicated spares (>= 0).
    lam : active-component failure rate (lambda).
    t   : mission time.
    rho : switching success probability (rho).

    Returns
    -------
    R(t) in [0, 1] : subsystem reliability at time t.
    """
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-lam * t)

    size = m + 2
    Q    = np.zeros((size, size))

    for n in range(m):
        Q[n, n + 1] = lam * rho
        Q[n, m + 1] = lam * (1.0 - rho)
        Q[n, n]     = -lam

    Q[m, m + 1] = lam
    Q[m, m]     = -lam

    P0    = np.zeros(size)
    P0[0] = 1.0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))


# -----------------------------------------------------------------------------
# 1.3  Mixed Strategy (per subsystem)
# -----------------------------------------------------------------------------

def reliability_mixed(a: int, b: int, lam: float, t: float,
                       rho: float) -> float:
    """
    Reliability of one subsystem under the Mixed strategy.

    'a' spares are active (rate lambda each); 'b = m-a' spares are cold-standby.
    Active spares are consumed first (both by spontaneous failure and when
    assigned to replace a failed primary or active component).  Standby spares
    are activated only after all active spares are depleted, with probability rho.

    The demand rate is lambda (single primary component per subsystem).

    Only REACHABLE (k, j) pairs form the state space (Section 3.6, Mixed):
      Phase 1 -- k = a, a-1, ..., 0  with  j = b  : n = (a-k)      = 0 ... a
      Phase 2 -- k = 0  with  j = b-1, ..., 0      : n = a+(b-j)   = a+1 ... m
    Total transient states = m+1; absorbing F at index m+1.

    Transition rates (demand rate = lambda for single primary):
      Phase 1 (k > 0, j = b):
        Q[n, n+1] = k.lambda + lambda = (k+1).lambda
        (active-spare spontaneous failure + primary demand -- both advance by 1)
      Boundary (k = 0, j = b):
        Q[a, a+1] = lambda.rho
        Q[a, m+1] = lambda.(1-rho)
      Phase 2 (k = 0, 0 < j < b):
        Q[n, n+1] = lambda.rho
        Q[n, m+1] = lambda.(1-rho)
      Last operational state (k = 0, j = 0):
        Q[m, m+1] = lambda
      Diagonal: Q[n, n] = -(sum of off-diagonal rates in row n)

    Parameters
    ----------
    a   : number of dedicated active redundant spares (1 <= a <= m-1).
    b   : number of cold-standby dedicated spares (b = m-a >= 1).
    lam : component failure rate (lambda).
    t   : mission time.
    rho : switching success probability for standby activation (rho).

    Returns
    -------
    R(t) in [0, 1] : subsystem reliability at time t.
    """
    m = a + b
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-lam * t)

    size = m + 2                          # m+1 transient states + 1 absorbing F
    Q    = np.zeros((size, size))

    # -- Phase 1: n = 0 ... a-1  (k = a, a-1, ..., 1;  j = b) ---------------
    # Both spontaneous active-spare failure (k.lambda) and primary demand (lambda)
    # consume one active spare -> same destination n+1.  Rates add to (k+1).lambda.
    for n in range(a):
        k           = a - n               # active spares remaining in this state
        rate        = (k + 1) * lam       # k.lambda (spontaneous) + lambda (demand)
        Q[n, n + 1] = rate
        Q[n, n]     = -rate

    # -- Boundary: n = a  (k = 0, j = b) -- active pool exhausted ------------
    Q[a, a + 1] = lam * rho
    Q[a, m + 1] = lam * (1.0 - rho)
    Q[a, a]     = -lam                    # lambda.rho + lambda.(1-rho) = lambda

    # -- Phase 2: n = a+1 ... m-1  (k = 0, j = b-1, ..., 1) -----------------
    for n in range(a + 1, m):
        Q[n, n + 1] = lam * rho
        Q[n, m + 1] = lam * (1.0 - rho)
        Q[n, n]     = -lam

    # -- Last operational state: n = m  (k = 0, j = 0) -----------------------
    Q[m, m + 1] = lam
    Q[m, m]     = -lam

    P0    = np.zeros(size)
    P0[0] = 1.0                           # (k=a, j=b): no spares used yet

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))


# -----------------------------------------------------------------------------
# 1.4  K-Mixed Strategy (per subsystem)
# -----------------------------------------------------------------------------

def reliability_kmixed(a: int, b: int, lam: float, t: float,
                        rho: float) -> float:
    """
    Reliability of one subsystem under the K-Mixed strategy.

    Extends Mixed: whenever an active spare is lost (spontaneous failure or
    assignment to a failed primary), a replenishment attempt is made from the
    standby pool with success probability rho.  All (k, j) combinations are
    reachable because replenishment can restore the active pool.

    The demand rate is lambda (single primary component per subsystem).

    Column-major state indexing (Section 3.6, K-Mixed):
      n(k, j) = (a+1).(b-j) + (a-k)
    Total transient states S = (a+1).(b+1); absorbing F at index S.

    Transition rates from state (k, j):

      (A) Spontaneous active-spare failure  [only if k > 0; rate = k.lambda]:
          j > 0 : -> (k,   j-1)  at k.lambda.rho        (replenish success)
                  -> (k-1, j  )  at k.lambda.(1-rho)    (replenish failure)
          j = 0 : -> (k-1, j  )  at k.lambda

      (B) Primary component failure demand  [rate = lambda]:
          k > 0, j > 0 : -> (k,   j-1)  at lambda.rho    (assign + replenish success)
                         -> (k-1, j  )  at lambda.(1-rho)(assign + replenish failure)
          k > 0, j = 0 : -> (k-1, j  )  at lambda
          k = 0, j > 0 : -> (0,   j-1)  at lambda.rho    (direct standby activation)
                         -> F           at lambda.(1-rho) (activation failure -> F)
          k = 0, j = 0 : -> F           at lambda

      Diagonal: Q[n, n] = -(sum of all off-diagonal rates in row n).

    Multiple (k, j) -> same target state paths exist; rates are ACCUMULATED
    (+=) rather than directly assigned to prevent overwrite errors.

    Parameters
    ----------
    a   : initial number of dedicated active redundant spares (1 <= a <= m-1).
    b   : initial number of cold-standby dedicated spares (b = m-a >= 1).
    lam : component failure rate (lambda).
    t   : mission time.
    rho : switching / replenishment success probability (rho).

    Returns
    -------
    R(t) in [0, 1] : subsystem reliability at time t.
    """
    m = a + b
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-lam * t)

    S    = (a + 1) * (b + 1)             # total transient states
    size = S + 1                          # + absorbing failure state F
    Q    = np.zeros((size, size))
    F    = S                              # index of absorbing failure state

    def idx(k: int, j: int) -> int:
        """Column-major flat index for state (k remaining active, j remaining standby)."""
        return (a + 1) * (b - j) + (a - k)

    # -- Fill off-diagonal entries --------------------------------------------
    for j in range(b, -1, -1):
        for k in range(a, -1, -1):
            n = idx(k, j)

            # (A) Spontaneous failure of active spares
            if k > 0:
                active_fail = k * lam
                if j > 0:
                    # Standby available: attempt replenishment
                    Q[n, idx(k,     j - 1)] += active_fail * rho
                    Q[n, idx(k - 1, j    )] += active_fail * (1.0 - rho)
                else:
                    # No standby: active is simply lost
                    Q[n, idx(k - 1, j)] += active_fail

            # (B) Primary component failure demand (rate = lambda per subsystem)
            demand = lam

            if k > 0:
                # Assign active spare to failed primary; attempt replenishment
                if j > 0:
                    Q[n, idx(k,     j - 1)] += demand * rho
                    Q[n, idx(k - 1, j    )] += demand * (1.0 - rho)
                else:
                    Q[n, idx(k - 1, j)] += demand

            elif j > 0:
                # No active spares; attempt direct standby activation
                Q[n, idx(0, j - 1)] += demand * rho
                Q[n, F]             += demand * (1.0 - rho)

            else:
                # k = 0, j = 0: no spares at all -> failure
                Q[n, F] += demand

    # -- Diagonal: negative row sum -------------------------------------------
    for n in range(S):
        Q[n, n] = -np.sum(Q[n, :])
    # Q[F, F] = 0 (absorbing; already zero by initialisation)

    P0    = np.zeros(size)
    P0[0] = 1.0                           # idx(a, b) = 0: full spare pool at t=0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:S]))


# =============================================================================
# Section 2 -- Per-Subsystem Reliability Dispatcher and Fitness Function
# =============================================================================

def compute_subsystem_reliability(triplet: list, lam: float, t: float,
                                   rho: float) -> float:
    """
    Compute reliability for one subsystem given its allocation triplet [m, s, a].

    Parameters
    ----------
    triplet : [m, s, a] for this subsystem.
    lam     : component failure rate (lambda).
    t       : mission time.
    rho     : switching success probability (rho).

    Returns
    -------
    R_i(t) in [0, 1], or -inf for invalid configurations.
    """
    m, s, a = int(triplet[0]), int(triplet[1]), int(triplet[2])

    if s == 0:                            # Active
        return reliability_active(m, lam, t)

    if s == 1:                            # Standby
        return reliability_standby(m, lam, t, rho)

    if s in (2, 3):                       # Mixed or K-Mixed
        if not (1 <= a <= m - 1):
            return -math.inf              # infeasible split
        b = m - a
        if s == 2:
            return reliability_mixed(a, b, lam, t, rho)
        else:
            return reliability_kmixed(a, b, lam, t, rho)

    return -math.inf                      # unknown strategy index


#: Large penalty multiplier for constraint violations (consistent with SRAP.py).
_PENALTY_M = 1.0e9


def fitness(solution: list, N: int, lam: float, t: float,
            rho: float, constraints: dict) -> float:
    """
    Penalised fitness for a Dedicated-RAP candidate solution.

    Fitness = R_sys(t)  -  M * sum max(0, resource_usage - limit)

    System reliability (series system of independent subsystems):
      R_sys = product_{i=1}^{N} R_i(t)

    Global resource usage across all N subsystems:
      Cost / Weight / Volume : sum_i (1 + m(i)) * per_unit   (1 primary + m(i) spares)
      Power                  : sum_i (active components in subsystem i) * per_unit
        Active  (s=0) : 1 + m(i) active components per subsystem.
        Standby (s=1) : 1        active component  per subsystem.
        Mixed/K-Mixed (s in {2,3}) : 1 + a(i) active components per subsystem.

    Parameters
    ----------
    solution    : list of N triplets [[m(1),s(1),a(1)], ..., [m(N),s(N),a(N)]].
    N           : number of subsystems.
    lam         : component failure rate (lambda).
    t           : mission time.
    rho         : switching success probability (rho).
    constraints : dict with keys 'c','C','w','W','v','V','p','P'.

    Returns
    -------
    Penalised fitness (float).  Higher is better.
    """
    R_sys            = 1.0
    total_components = 0
    total_active     = 0

    for triplet in solution:
        m, s, a = int(triplet[0]), int(triplet[1]), int(triplet[2])

        R_i = compute_subsystem_reliability(triplet, lam, t, rho)
        if R_i <= 0.0 or R_i == -math.inf:
            return -math.inf              # infeasible subsystem

        R_sys            *= R_i
        total_components += 1 + m         # 1 primary + m dedicated spares

        if s == 0:
            total_active += 1 + m         # all components active
        elif s == 1:
            total_active += 1             # only the primary is active
        else:                             # s in {2, 3}
            total_active += 1 + a         # primary + a active spares

    # -- Constraint penalty ---------------------------------------------------
    violation = 0.0
    for res_key, max_key in [('c', 'C'), ('w', 'W'), ('v', 'V')]:
        if res_key in constraints and max_key in constraints:
            usage = total_components * constraints[res_key]
            limit = constraints[max_key]
            if usage > limit:
                violation += usage - limit

    if 'p' in constraints and 'P' in constraints:
        power_usage = total_active * constraints['p']
        if power_usage > constraints['P']:
            violation += power_usage - constraints['P']

    return R_sys - _PENALTY_M * violation


# =============================================================================
# Section 3 -- Solution Repair
# =============================================================================

def repair_triplet(triplet: list, max_m: int) -> list:
    """
    Enforce strategy-consistency for a single subsystem triplet [m, s, a].

    Applies the same repair rules as SRAP.py:
      - m clamped to [0, max_m].
      - s clamped to {0, 1, 2, 3}.
      - Pure strategies (s in {0, 1}): a = 0.
      - Mixed strategies (s in {2, 3}) with m >= 2: a clamped to [1, m-1].
      - Mixed strategies with m < 2: downgraded to a pure strategy.
    """
    m, s, a = int(triplet[0]), int(triplet[1]), int(triplet[2])

    m = max(0, min(max_m, m))
    s = max(0, min(3, s))

    if s in (2, 3):
        if m < 2:
            s = random.randint(0, 1)
            a = 0
        else:
            a = max(1, min(m - 1, a))
    else:
        a = 0

    return [m, s, a]


def repair(solution: list, max_m: int) -> list:
    """
    Repair all N subsystem triplets in a solution.

    Parameters
    ----------
    solution : list of N triplets.
    max_m    : per-subsystem upper bound on m.

    Returns
    -------
    Repaired solution (new list of repaired triplets).
    """
    return [repair_triplet(tri, max_m) for tri in solution]


def _random_triplet(max_m: int) -> list:
    """Generate one feasible random [m, s, a] triplet for a single subsystem."""
    m = random.randint(0, max_m)
    s = random.randint(0, 3)
    if s in (2, 3) and m >= 2:
        a = random.randint(1, m - 1)
    else:
        a = 0
    return repair_triplet([m, s, a], max_m)


def _compute_max_m_per(N: int, constraints: dict) -> int:
    """
    Estimate the per-subsystem upper bound on m from the tightest resource.

    Each subsystem has 1 primary + m(i) spares, so total components across
    all subsystems = sum_i (1 + m(i)) >= N + sum_i m(i).  A conservative
    per-subsystem bound is floor(limit / (N * per_unit)) - 1.
    Falls back to 20 if no binding constraint is given.
    """
    bounds = []
    for res_key, max_key in [('c', 'C'), ('w', 'W'), ('v', 'V')]:
        if res_key in constraints and max_key in constraints:
            per = constraints[res_key]
            if per > 0 and N > 0:
                bounds.append(int(constraints[max_key] / (N * per)) - 1)
    if 'p' in constraints and 'P' in constraints:
        per = constraints['p']
        if per > 0 and N > 0:
            bounds.append(int(constraints['P'] / (N * per)) - 1)

    return max(0, min(bounds) if bounds else 20)


# =============================================================================
# Section 4 -- Simulated Annealing Local Search
# =============================================================================

def sa_refine(solution: list, N: int, lam: float, t: float, rho: float,
              constraints: dict, max_m: int,
              T0: float = 100.0, alpha: float = 0.95,
              T_min: float = 0.1, inner_loop: int = 10,
              max_attempts: int = 50) -> tuple:
    """
    Refine a Dedicated-RAP solution using Simulated Annealing (SA).

    The neighbourhood is generated by selecting one subsystem at random, then
    perturbing one of its three genes (m, s, or a) -- identical in spirit to
    the S-RAP SA (SRAP.py), extended to operate on a per-subsystem triplet
    chosen from the N-triplet solution.

    SA parameters (Section 3.7.2, consistent with SRAP.py):
      T0 = 100, alpha = 0.95, T_min = 0.1, inner_loop = 10 per temperature level.

    Parameters
    ----------
    solution         : list of N triplets (current solution).
    N                : number of subsystems.
    lam, t, rho      : system parameters.
    constraints      : resource constraint dict.
    max_m            : per-subsystem upper bound on m.
    T0, alpha, T_min, inner_loop, max_attempts : SA hyper-parameters.

    Returns
    -------
    (best_solution, best_fitness) tuple.  Returns the input if no improvement.
    """
    current     = [tri[:] for tri in solution]
    current_fit = fitness(current, N, lam, t, rho, constraints)
    best        = [tri[:] for tri in current]
    best_fit    = current_fit
    T           = T0

    while T >= T_min:
        for _ in range(inner_loop):
            # -- Select one subsystem and one gene to perturb -----------------
            neighbour = None
            for _attempt in range(max_attempts):
                cand  = [tri[:] for tri in current]
                sub_i = random.randint(0, N - 1)    # which subsystem
                gene  = random.randint(0, 2)         # 0->m, 1->s, 2->a

                if gene == 0:
                    cand[sub_i][0] = max(
                        0, min(max_m, cand[sub_i][0] + random.choice((-1, 1)))
                    )
                elif gene == 1:
                    cand[sub_i][1] = random.randint(0, 3)
                else:                                # gene == 2
                    if cand[sub_i][1] not in (2, 3):
                        continue                     # a perturbation not applicable
                    new_a = cand[sub_i][2] + random.choice((-1, 1))
                    if not (1 <= new_a <= cand[sub_i][0] - 1):
                        continue                     # out of feasible range
                    cand[sub_i][2] = new_a

                cand     = repair(cand, max_m)
                cand_fit = fitness(cand, N, lam, t, rho, constraints)
                if cand_fit > -math.inf:
                    neighbour     = cand
                    neighbour_fit = cand_fit
                    break

            if neighbour is None:
                continue

            # -- Metropolis acceptance -----------------------------------------
            delta = neighbour_fit - current_fit
            if delta > 0 or random.random() < math.exp(delta / T):
                current     = neighbour
                current_fit = neighbour_fit
                if current_fit > best_fit:
                    best     = [tri[:] for tri in current]
                    best_fit = current_fit

        T *= alpha                                    # geometric cooling

    if best_fit > fitness(solution, N, lam, t, rho, constraints):
        return best, best_fit
    return [tri[:] for tri in solution], fitness(solution, N, lam, t, rho, constraints)


# =============================================================================
# Section 5 -- Hybrid GA-SA Optimisation
# =============================================================================

def hybrid_ga_sa(N: int, lam: float, t: float, rho: float,
                 constraints: dict,
                 pop_size: int    = 50,
                 num_gens: int    = 100,
                 cross_prob: float = 0.65,
                 mut_prob: float   = 0.10,
                 sa_freq: int     = 4) -> list:
    """
    Hybrid GA-SA for Dedicated-RAP optimisation.

    Optimises the per-subsystem allocation
      [[m(1),s(1),a(1)], ..., [m(N),s(N),a(N)]]
    to maximise system reliability subject to global resource constraints.

    GA operators (Section 3.7.1, consistent with SRAP.py):
      Initialisation : random feasible N-triplet solutions.
      Elitism        : top 10% copied to next generation unchanged.
      Selection      : tournament (size 3) for two parents.
      Crossover      : single-point at a subsystem boundary
                       (cut position chosen uniformly from 1 ... N-1);
                       offspring repaired for strategy consistency.
                       NOTE: crossover point is between subsystems (not
                       within a triplet), unlike the gene-level crossover
                       in SRAP.py.
      Mutation       : one gene of one randomly chosen subsystem perturbed
                       with probability mut_prob.
      SA             : applied to elite individuals every sa_freq generations.

    Parameters
    ----------
    N, lam, t, rho  : system parameters.
    constraints      : resource constraint dict.
    pop_size         : population size (default 50).
    num_gens         : number of generations (default 100).
    cross_prob       : crossover probability (default 0.65).
    mut_prob         : mutation probability (default 0.10).
    sa_freq          : SA application interval in generations (default 10).

    Returns
    -------
    Best list of N triplets found.
    """
    pop_size = int(pop_size)
    num_gens = int(num_gens)
    sa_freq  = int(sa_freq)
    max_m    = _compute_max_m_per(N, constraints)

    if pop_size < 4:
        raise ValueError("pop_size must be at least 4.")
    if N < 1:
        raise ValueError("N must be at least 1.")

    # -- 1. Initialisation ----------------------------------------------------
    population = [
        repair([_random_triplet(max_m) for _ in range(N)], max_m)
        for _ in range(pop_size)
    ]

    # -- 2. Generational loop -------------------------------------------------
    for gen in range(num_gens):

        fits = [fitness(ind, N, lam, t, rho, constraints) for ind in population]

        # 2a. Elitism: preserve top 10%
        elite_count = max(1, int(0.10 * pop_size))
        elite_idx   = sorted(range(pop_size), key=lambda i: fits[i],
                             reverse=True)[:elite_count]
        elites      = [[tri[:] for tri in population[i]] for i in elite_idx]

        # 2b. Periodic SA local search on elites
        if gen > 0 and gen % sa_freq == 0:
            for i, elite in enumerate(elites):
                refined, _ = sa_refine(elite, N, lam, t, rho, constraints, max_m)
                elites[i]  = refined

        # 2c. Build next generation starting from elites
        new_pop = [[tri[:] for tri in e] for e in elites]

        while len(new_pop) < pop_size:
            # Tournament selection (size 3) for two parents
            p1 = max(random.sample(population, 3),
                     key=lambda x: fitness(x, N, lam, t, rho, constraints))
            p2 = max(random.sample(population, 3),
                     key=lambda x: fitness(x, N, lam, t, rho, constraints))

            # Single-point crossover at a subsystem boundary
            if random.random() < cross_prob and N > 1:
                cut   = random.randint(1, N - 1)
                child = [tri[:] for tri in p1[:cut]] + \
                        [tri[:] for tri in p2[cut:]]
            else:
                child = [tri[:] for tri in (p1 if random.random() < 0.5 else p2)]

            # Mutation: perturb one gene of one randomly selected subsystem
            if random.random() < mut_prob:
                sub_i = random.randint(0, N - 1)
                gene  = random.randint(0, 2)

                if gene == 0:
                    child[sub_i][0] = max(
                        0, min(max_m, child[sub_i][0] + random.choice((-1, 1)))
                    )
                elif gene == 1:
                    child[sub_i][1] = random.randint(0, 3)
                else:
                    if child[sub_i][1] in (2, 3) and child[sub_i][0] >= 2:
                        new_a           = child[sub_i][2] + random.choice((-1, 1))
                        child[sub_i][2] = max(1, min(child[sub_i][0] - 1, new_a))

            new_pop.append(repair(child, max_m))

        population = new_pop

    # -- 3. Return best individual from final population ----------------------
    fits   = [fitness(ind, N, lam, t, rho, constraints) for ind in population]
    best_i = int(np.argmax(fits))
    return population[best_i]


# =============================================================================
# Section 6 -- Bayesian Optimisation for GA Hyper-parameter Tuning
# =============================================================================
#
# Overview (Section 3.7.3)
# ------------------------
# Bayesian Optimisation (BO) treats the average system reliability produced
# by hybrid_ga_sa() as a black-box objective f(theta) over the hyper-parameter
# space theta = (pop_size, num_gens, cross_prob, mut_prob).  A Gaussian Process
# (GP) surrogate is fitted to all observed (theta, f(theta)) pairs and an
# acquisition function -- Expected Improvement (EI) -- is maximised to propose
# the next evaluation point, balancing exploration vs. exploitation.
#
# The Dedicated-RAP BO is structurally identical to the S-RAP BO (SRAP.py).
# The only difference is that the objective f(theta) calls the Dedicated-RAP
# hybrid_ga_sa(), whose fitness is the *product* of N subsystem reliabilities
# rather than a single shared-pool reliability.
#
# Protocol (manuscript Section 3.7.3):
#   - 10 initial random configurations drawn via Latin Hypercube Sampling.
#   - 50 BO iterations, each proposing and evaluating one new configuration.
#   - Each evaluation averages BO_REPLICATES (default 3) independent GA-SA
#     runs to reduce stochastic noise from the evolutionary operators.
#   - Total GA-SA calls: (10 + 50) x 3 = 180.
#
# GP surrogate
# ------------
# A squared-exponential (RBF) kernel with unit length-scale is used after
# inputs are normalised to [0, 1]:
#   K_ij = exp( -0.5 * ||theta_i - theta_j||^2 / l^2 ),  l = 1.0
# A small noise term sigma_n^2 * I is added for numerical stability.
# Predictive mean and variance at a new point theta_*:
#   mu(theta_*)  = k_*^T (K + sigma_n^2 I)^{-1} y
#   s^2(theta_*) = k(theta_*, theta_*) - k_*^T (K + sigma_n^2 I)^{-1} k_*
#
# Expected Improvement acquisition
# ---------------------------------
#   EI(theta) = (mu(theta) - f_best - xi) * Phi(Z) + sigma(theta) * phi(Z)
#   Z = (mu(theta) - f_best - xi) / sigma(theta),  xi = 0.01
#   Phi = standard normal CDF,  phi = standard normal PDF.
# =============================================================================

# -- Internal BO constants ----------------------------------------------------
_BO_NOISE   = 1e-6    # GP observation noise sigma_n^2 (jitter for stability)
_BO_EI_XI   = 0.01    # Exploration-exploitation trade-off xi in EI
_BO_N_CANDS = 500     # Random candidates evaluated per BO iteration


def _normalise(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Scale each column of X from [lo, hi] to [0, 1]."""
    return (X - lo) / (hi - lo + 1e-12)


def _rbf_kernel(X1: np.ndarray, X2: np.ndarray,
                length_scale: float = 1.0) -> np.ndarray:
    """
    Squared-exponential (RBF) kernel matrix between rows of X1 and X2.

    K[i, j] = exp( -0.5 * ||X1[i] - X2[j]||^2 / l^2 )

    Computed efficiently via the identity:
      ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b^T

    Parameters
    ----------
    X1, X2       : 2-D arrays of shape (n1, d) and (n2, d).
    length_scale : kernel length-scale l (applied after normalisation to [0,1]).

    Returns
    -------
    K : (n1 x n2) kernel matrix.
    """
    sq1     = np.sum(X1 ** 2, axis=1, keepdims=True)   # (n1, 1)
    sq2     = np.sum(X2 ** 2, axis=1, keepdims=True)   # (n2, 1)
    sq_dist = sq1 + sq2.T - 2.0 * (X1 @ X2.T)
    sq_dist = np.maximum(sq_dist, 0.0)                  # numerical safety
    return np.exp(-0.5 * sq_dist / length_scale ** 2)


def _gp_predict(X_train: np.ndarray, y_train: np.ndarray,
                X_new: np.ndarray) -> tuple:
    """
    Gaussian Process posterior mean and standard deviation at X_new.

    Uses a unit-length-scale RBF kernel (inputs pre-normalised to [0, 1])
    with a small diagonal noise term for numerical stability.  A Cholesky
    factorisation is used for efficiency; falls back to direct matrix
    inversion if the Cholesky decomposition fails.

    Parameters
    ----------
    X_train : (n x d) normalised training inputs.
    y_train : (n,)   observed objective values.
    X_new   : (m x d) normalised query points.

    Returns
    -------
    mu    : (m,) posterior predictive mean.
    sigma : (m,) posterior predictive standard deviation (>= 0).
    """
    n = X_train.shape[0]
    K     = _rbf_kernel(X_train, X_train) + _BO_NOISE * np.eye(n)
    k_new = _rbf_kernel(X_new,   X_train)               # (m x n)

    try:
        L     = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
        v     = np.linalg.solve(L, k_new.T)             # (n x m)
        mu    = k_new @ alpha
        var   = 1.0 - np.sum(v ** 2, axis=0)
    except np.linalg.LinAlgError:
        # Fallback: add more jitter and use direct inversion
        K    += 1e-4 * np.eye(n)
        K_inv = np.linalg.inv(K)
        mu    = k_new @ K_inv @ y_train
        var   = 1.0 - np.sum((k_new @ K_inv) * k_new, axis=1)

    sigma = np.sqrt(np.maximum(var, 0.0))
    return mu, sigma


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray,
                           f_best: float, xi: float = _BO_EI_XI) -> np.ndarray:
    """
    Expected Improvement acquisition function (maximisation variant).

    EI(theta) = (mu - f_best - xi) * Phi(Z) + sigma * phi(Z)
    where Z = (mu - f_best - xi) / sigma.

    EI is set to 0 where sigma is negligibly small (no predictive uncertainty
    means no expected improvement is possible).

    Parameters
    ----------
    mu, sigma : GP posterior mean and std at candidate points.
    f_best    : best objective value observed so far.
    xi        : exploration jitter (default 0.01).

    Returns
    -------
    ei : (n,) Expected Improvement values (>= 0).
    """
    ei    = np.zeros_like(mu)
    valid = sigma > 1e-8
    Z     = (mu[valid] - f_best - xi) / sigma[valid]
    ei[valid] = (mu[valid] - f_best - xi) * norm.cdf(Z) + sigma[valid] * norm.pdf(Z)
    return np.maximum(ei, 0.0)


def _latin_hypercube(n_samples: int, bounds: dict,
                     param_names: list) -> np.ndarray:
    """
    Generate n_samples points using a Latin Hypercube design.

    Each dimension is divided into n_samples equal intervals; one point is
    drawn uniformly at random from each interval, then the columns are
    independently shuffled.  This provides better space-filling coverage
    than pure random sampling, which is important for the small initial
    budget (n_init = 10).

    Parameters
    ----------
    n_samples   : number of sample points.
    bounds      : dict mapping param name -> (lo, hi).
    param_names : ordered list of parameter names.

    Returns
    -------
    X : (n_samples x d) array in the original (un-normalised) parameter space.
    """
    d = len(param_names)
    X = np.zeros((n_samples, d))
    for col, name in enumerate(param_names):
        lo, hi    = bounds[name]
        intervals = np.linspace(lo, hi, n_samples + 1)
        points    = [random.uniform(intervals[i], intervals[i + 1])
                     for i in range(n_samples)]
        random.shuffle(points)
        X[:, col] = points
    return X


def _decode_params(x: np.ndarray, param_names: list) -> dict:
    """
    Convert a raw parameter vector to a typed dict for hybrid_ga_sa().

    pop_size and num_gens are rounded to the nearest integer (minimum 4);
    cross_prob and mut_prob are clipped to the open interval (0, 1).
    """
    params = {}
    for name, val in zip(param_names, x):
        if name in ("pop_size", "num_gens"):
            params[name] = max(4, int(round(float(val))))
        else:
            params[name] = float(np.clip(val, 1e-3, 1.0 - 1e-3))
    return params


def bayesian_optimisation(N: int, lam: float, t: float, rho: float,
                           constraints: dict,
                           param_bounds: dict,
                           n_init: int   = 10,
                           n_iter: int   = 50,
                           replicates: int = 3,
                           verbose: bool = True) -> dict:
    """
    Bayesian Optimisation (BO) for tuning Dedicated-RAP GA-SA hyper-parameters.

    Tunes the four GA hyper-parameters that most influence solution quality
    and computation time (Section 3.7.3):
      - pop_size   : population size.
      - num_gens   : number of generations.
      - cross_prob : crossover probability.
      - mut_prob   : mutation probability.

    The objective f(theta) is the average system reliability (fitness) returned
    by hybrid_ga_sa() over `replicates` independent runs with hyper-parameter
    vector theta.  Averaging reduces stochastic noise inherent in GA-SA.

    For Dedicated-RAP, f(theta) is the product of N subsystem reliabilities
    (series system), penalised for constraint violations, which is a noisier
    and higher-dimensional landscape than S-RAP -- making BO tuning especially
    beneficial for larger N.

    Protocol (manuscript Section 3.7.3):
      1. Draw n_init configurations via Latin Hypercube Sampling (LHS).
      2. For each of n_iter BO iterations:
         a. Fit a GP surrogate to all observed (theta, f(theta)) pairs.
         b. Maximise Expected Improvement over _BO_N_CANDS random candidates.
         c. Evaluate f at the chosen candidate (averaged over replicates runs).
         d. Append the new observation to the training set.
      3. Return the configuration theta* with the highest observed f(theta).

    Parameters
    ----------
    N, lam, t, rho : system parameters (passed directly to hybrid_ga_sa).
    constraints    : resource constraint dict.
    param_bounds   : dict mapping param name -> (lo, hi).
                     Recommended defaults (manuscript):
                       {'pop_size':   (20, 200),
                        'num_gens':   (50, 500),
                        'cross_prob': (0.50, 0.90),
                        'mut_prob':   (0.01, 0.20)}
    n_init         : number of initial LHS samples  (default 10).
    n_iter         : number of BO iterations         (default 50).
    replicates     : GA-SA runs averaged per evaluation (default 3).
    verbose        : if True, print progress after each BO iteration.

    Returns
    -------
    best_params : dict of tuned GA hyper-parameters ready to pass to
                  hybrid_ga_sa() via **best_params.
    """
    param_names = list(param_bounds.keys())
    lo = np.array([param_bounds[p][0] for p in param_names], dtype=float)
    hi = np.array([param_bounds[p][1] for p in param_names], dtype=float)

    # -- Helper: evaluate objective at one raw parameter vector ---------------
    def _evaluate(x: np.ndarray) -> float:
        """Average fitness over `replicates` independent GA-SA runs."""
        params = _decode_params(x, param_names)
        scores = []
        for _ in range(replicates):
            sol   = hybrid_ga_sa(N, lam, t, rho, constraints, **params)
            scores.append(fitness(sol, N, lam, t, rho, constraints))
        return float(np.mean(scores))

    # -- Phase 1: Latin Hypercube initialisation ------------------------------
    if verbose:
        print(f"  [BO] Initialisation: {n_init} Latin Hypercube samples "
              f"({replicates} replicates each) ...")

    X_raw  = _latin_hypercube(n_init, param_bounds, param_names)
    y      = np.array([_evaluate(X_raw[i]) for i in range(n_init)])
    X_norm = _normalise(X_raw, lo, hi)

    if verbose:
        print(f"  [BO] Init complete. Best reliability so far: {float(np.max(y)):.6f}")

    # -- Phase 2: BO iterations -----------------------------------------------
    for it in range(1, n_iter + 1):
        f_best = float(np.max(y))

        # Sample random candidates and rank by Expected Improvement
        cands_raw  = np.random.uniform(lo, hi, size=(_BO_N_CANDS, len(param_names)))
        cands_norm = _normalise(cands_raw, lo, hi)

        mu, sigma  = _gp_predict(X_norm, y, cands_norm)
        ei         = _expected_improvement(mu, sigma, f_best)

        best_idx   = int(np.argmax(ei))
        x_new_raw  = cands_raw[best_idx]
        x_new_norm = cands_norm[best_idx]

        # Evaluate the selected candidate
        y_new = _evaluate(x_new_raw)

        # Append to observation sets (both raw and normalised)
        X_raw  = np.vstack([X_raw,  x_new_raw])
        X_norm = np.vstack([X_norm, x_new_norm])
        y      = np.append(y, y_new)

        if verbose:
            params_str = ", ".join(
                f"{n}={_decode_params(x_new_raw, param_names)[n]}"
                for n in param_names
            )
            print(f"  [BO] Iter {it:>3}/{n_iter}  "
                  f"f={y_new:.6f}  best={float(np.max(y)):.6f}  "
                  f"[{params_str}]")

    # -- Return configuration with highest observed objective -----------------
    best_idx    = int(np.argmax(y))
    best_params = _decode_params(X_raw[best_idx], param_names)

    if verbose:
        print(f"\n  [BO] Tuning complete.")
        print(f"  [BO] Best reliability  : {float(np.max(y)):.6f}")
        print(f"  [BO] Best parameters   : {best_params}")

    return best_params


# =============================================================================
# Section 7 -- Problem Configuration
# =============================================================================

# -- System parameters --------------------------------------------------------
SYSTEM_CONFIG = {
    "N"   : 5,         # Number of subsystems (series structure)
    "lam" : 0.005,     # Component failure rate lambda  [failures / time unit]
    "t"   : 100,       # Mission time                  [time units]
    "rho" : 0.95,      # Switching success probability rho
}

# -- Resource constraints -----------------------------------------------------
# Per-unit and total-maximum values for cost, weight, volume, and power.
# Applied globally across all N subsystems combined.
# IMPORTANT: use the same values as in SRAP.py for a fair comparison.
CONSTRAINTS = {
    "c" : 20,   "C" : 200,    # Cost   : 20 per component, max total 200
    "w" : 5,    "W" : 100,    # Weight : 5  per component, max total 100
    "v" : 5,    "V" : 100,    # Volume : 5  per component, max total 100
    "p" : 2,    "P" : 50,     # Power  : 2  per active component, max total 50
}

# -- GA-SA default hyper-parameters -------------------------------------------
# Used directly when USE_BO = False, and as a fallback if BO fails.
# sa_freq is never tuned by BO (it controls SA integration frequency, not
# solution quality in isolation) and is always taken from these defaults.
GA_PARAMS = {
    "pop_size"   : 50,     # population size
    "num_gens"   : 100,    # number of generations
    "cross_prob" : 0.65,   # crossover probability
    "mut_prob"   : 0.10,   # mutation probability
    "sa_freq"    : 10,     # SA trigger interval (generations); not tuned by BO
}

# -- Bayesian Optimisation configuration --------------------------------------
BO_CONFIG = {
    # Set to True to tune GA hyper-parameters before the final optimisation.
    # Set to False to use GA_PARAMS directly (faster; no BO overhead).
    "USE_BO"   : False,

    # Search bounds for the four tunable GA hyper-parameters (Section 3.7.3).
    # pop_size and num_gens are treated as integers; probabilities as floats.
    "param_bounds" : {
        "pop_size"   : (20,   200),   # population size
        "num_gens"   : (50,   500),   # number of generations
        "cross_prob" : (0.50, 0.90),  # crossover probability
        "mut_prob"   : (0.01, 0.20),  # mutation probability
    },

    # BO protocol parameters (manuscript Section 3.7.3).
    "n_init"    : 10,    # Latin Hypercube initial samples
    "n_iter"    : 50,    # BO iterations after initialisation
    "replicates": 3,     # GA-SA runs averaged per BO evaluation (noise reduction)
    "verbose"   : True,  # print BO progress to console
}


# =============================================================================
# Section 8 -- Main Entry Point
# =============================================================================

def main() -> None:
    """
    Run the Dedicated-RAP optimisation and print per-subsystem results.

    Workflow
    --------
    1. [Optional] If BO_CONFIG['USE_BO'] is True, run Bayesian Optimisation
       to tune pop_size, num_gens, cross_prob, and mut_prob.  The protocol
       follows the manuscript (Section 3.7.3): 10 Latin Hypercube initial
       samples + 50 BO iterations, each averaging 3 GA-SA replicates.
       BO is especially beneficial for larger N, where the per-subsystem
       fitness landscape is noisier and more sensitive to hyper-parameters.
    2. Run the final Hybrid GA-SA with the selected (tuned or default) params.
    3. Display the per-subsystem allocation [m(i), s(i), a(i)], the
       individual subsystem reliabilities R_i(t), the overall system
       reliability (product), and total execution time.
    """
    strategy_names = {0: "Active", 1: "Standby", 2: "Mixed", 3: "K-Mixed"}

    N   = SYSTEM_CONFIG["N"]
    lam = SYSTEM_CONFIG["lam"]
    t   = SYSTEM_CONFIG["t"]
    rho = SYSTEM_CONFIG["rho"]

    print("=" * 60)
    print("  Dedicated-RAP: Dedicated Redundancy Allocation Problem")
    print("=" * 60)
    print(f"  System : N={N} subsystems, lambda={lam}, t={t}, rho={rho}")

    t_start = time.perf_counter()

    # -- Step 1: hyper-parameter selection ------------------------------------
    if BO_CONFIG["USE_BO"]:
        print("-" * 60)
        print("  Phase 1 -- Bayesian Optimisation for GA parameter tuning")
        print(f"             {BO_CONFIG['n_init']} init samples + "
              f"{BO_CONFIG['n_iter']} iterations x "
              f"{BO_CONFIG['replicates']} replicates")
        print("-" * 60)

        tuned = bayesian_optimisation(
            N, lam, t, rho, CONSTRAINTS,
            param_bounds = BO_CONFIG["param_bounds"],
            n_init       = BO_CONFIG["n_init"],
            n_iter       = BO_CONFIG["n_iter"],
            replicates   = BO_CONFIG["replicates"],
            verbose      = BO_CONFIG["verbose"],
        )

        # Merge tuned values into GA_PARAMS; keep sa_freq from defaults
        ga_params = {**GA_PARAMS, **tuned}
        t_bo = time.perf_counter() - t_start
        print(f"\n  [BO] Tuning time : {t_bo:.1f} s")

    else:
        ga_params = GA_PARAMS.copy()
        print(f"  GA-SA  : pop={ga_params['pop_size']}, "
              f"gens={ga_params['num_gens']}, "
              f"pc={ga_params['cross_prob']}, "
              f"pm={ga_params['mut_prob']}, "
              f"sa_freq={ga_params['sa_freq']}")

    # -- Step 2: final GA-SA run ----------------------------------------------
    print("-" * 60)
    print("  Phase 2 -- Final Hybrid GA-SA optimisation")
    print(f"             pop={ga_params['pop_size']}, "
          f"gens={ga_params['num_gens']}, "
          f"pc={ga_params['cross_prob']:.3f}, "
          f"pm={ga_params['mut_prob']:.3f}, "
          f"sa_freq={ga_params['sa_freq']}")
    print("-" * 60)

    best = hybrid_ga_sa(N, lam, t, rho, CONSTRAINTS, **ga_params)

    elapsed = time.perf_counter() - t_start

    # -- Step 3: results ------------------------------------------------------
    print("  Per-subsystem allocation:")
    R_sys = 1.0
    for i, triplet in enumerate(best):
        m, s, a = triplet
        R_i     = compute_subsystem_reliability(triplet, lam, t, rho)
        R_sys  *= R_i
        strat   = strategy_names.get(s, "?")
        print(f"    Subsystem {i+1}: m={m}, s={s} ({strat}), a={a}"
              f"  ->  R_i={R_i:.6f}")

    print(f"  System reliability R(t) = {R_sys:.6f}")
    print(f"  Fitness                 = "
          f"{fitness(best, N, lam, t, rho, CONSTRAINTS):.6f}")
    print(f"  Total time              = {elapsed:.3f} s")
    print("=" * 60)


if __name__ == "__main__":
    main()
