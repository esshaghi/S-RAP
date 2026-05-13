"""
S-RAP: Shared Redundancy Allocation Problem
============================================
Computes system reliability for a shared spare pool under four redundancy
strategies (Active, Standby, Mixed, K-Mixed) and optimises the allocation
[m, s, a] using a Hybrid Genetic Algorithm – Simulated Annealing (GA-SA).

Reference
---------
Khayami et al., "S-RAP: A Shared Redundancy Allocation Framework for
Multi-Strategy Reliability Optimisation", manuscript (2024/2025).

System Model
------------
* N identical subsystems arranged in series (system fails if any subsystem
  fails without a replacement spare).
* A single shared spare pool of m total redundant components is available to
  all subsystems.
* Each subsystem (and each active spare) fails independently at constant rate λ.
* Cold-standby spares have failure rate 0 until activated.
* Imperfect switching: a standby-to-active transition succeeds with
  probability ρ (failure-on-demand model; switching is instantaneous).
* Resource constraints: total cost, weight, volume, and power must not exceed
  specified limits.

Redundancy Strategies
---------------------
  s = 0 – Active  : all m spares operate from t = 0 (each at rate λ).
  s = 1 – Standby : all m spares in cold standby; activated on demand.
  s = 2 – Mixed   : a active spares, b = m–a cold-standby spares;
                    active spares are used first; standby activated only
                    after all active spares are depleted.
  s = 3 – K-Mixed : a active spares, b = m–a cold-standby spares;
                    replenishment from standby is attempted whenever an
                    active spare is lost (whether by spontaneous failure
                    or by assignment to a failed subsystem).

CTMC State Indexing (see manuscript Sections 3.4–3.5 for full derivation)
--------------------------------------------------------------------------
  Active  : n = number of failed components (0 … m operational; m+1 = F).
            Size (m+2) × (m+2).

  Standby : n = number of spares already used (0 … m operational; m+1 = F).
            Size (m+2) × (m+2).

  Mixed   : Only REACHABLE (k, j) pairs are states:
              Phase 1 – k = a, a-1, …, 0  with j = b  : n = (a–k)
              Phase 2 – k = 0             with j = b-1, …, 0 : n = a + (b–j)
            Equivalently n = (a–k) + (b–j) for reachable states.
            Total transient states = (a+1) + b = m+1; size (m+2) × (m+2).

  K-Mixed : ALL (k, j) combinations are reachable because replenishment can
            restore the active pool.  Column-major ordering (decreasing k
            within each j, then decreasing j):
              n(k, j) = (a+1)·(b–j) + (a–k)
            Total transient states S = (a+1)·(b+1); size (S+1) × (S+1).

Optimisation Encoding
---------------------
Each candidate solution is a triplet [m, s, a]:
  m  – total spares in shared pool        (integer ≥ 0)
  s  – strategy index ∈ {0, 1, 2, 3}     (integer)
  a  – active spares (used only for s∈{2,3}; strict 1 ≤ a ≤ m–1)

Dependencies
------------
  numpy, scipy  (pip install numpy scipy)

Usage
-----
  python SRAP.py

  Edit SYSTEM_CONFIG, CONSTRAINTS, and BO_CONFIG below, then run.
  Set USE_BO = False in BO_CONFIG to skip tuning and use the hard-coded
  GA defaults directly.  When USE_BO = True, Bayesian Optimisation tunes
  pop_size, num_gens, cross_prob, and mut_prob before the final GA-SA run.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import math
import random
import time

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
from scipy.linalg import expm          # matrix exponential for CTMC solution
from scipy.stats import norm           # Φ and φ for Expected Improvement (BO)

# =============================================================================
# Section 1 – CTMC Reliability Functions
# =============================================================================

def _solve_ctmc(Q: np.ndarray, P0: np.ndarray, t: float) -> np.ndarray:
    """
    Solve the Kolmogorov forward equation  dP/dt = P·Q  via matrix exponential.

    Parameters
    ----------
    Q  : (n×n) infinitesimal generator matrix (rows sum to 0).
    P0 : length-n initial probability vector.
    t  : mission time (t > 0).

    Returns
    -------
    Pt : length-n state-probability vector at time t.
    """
    return P0 @ expm(Q * t)


# -----------------------------------------------------------------------------
# 1.1  Active Strategy
# -----------------------------------------------------------------------------

def reliability_active(N: int, m: int, lam: float, t: float) -> float:
    """
    System reliability for the **Active** redundancy strategy.

    All M = N + m components operate from t = 0, each with failure rate `lam`.
    The system is operational while at least N components survive.  This is
    equivalent to a binomial sum (Eq. 5 in the manuscript) and is also
    computed via the CTMC for consistency.

    CTMC state indexing (Section 3.5.1):
      n = number of failed components so far (0 … m: operational; m+1: F).

    Transition rates:
      Q[n, n+1] = (M–n)·λ   for n = 0 … m–1   (any working component fails)
      Q[m, m+1] = N·λ                           (exactly N left; any fail → F)
      Q[n, n]   = –(M–n)·λ  for n = 0 … m      (row-sum = 0)

    Parameters
    ----------
    N   : number of subsystems (minimum required for operation).
    m   : number of active redundant spares in the shared pool.
    lam : component failure rate (λ).
    t   : mission time.

    Returns
    -------
    R(t) ∈ [0, 1] : system reliability at time t.
    """
    if t <= 0.0:
        return 1.0
    if m == 0:
        # No spares: reliability of a single component raised to N (series).
        return math.exp(-N * lam * t)

    M    = N + m
    size = m + 2                          # states n = 0…m plus absorbing F
    Q    = np.zeros((size, size))

    for n in range(m):                    # operational states 0 … m–1
        rate          = (M - n) * lam
        Q[n, n + 1]   = rate
        Q[n, n]       = -rate

    # Last operational state: exactly N working components remain
    Q[m, m + 1] = N * lam
    Q[m, m]     = -N * lam
    # Q[m+1, m+1] = 0  (absorbing; already zero)

    P0      = np.zeros(size)
    P0[0]   = 1.0                         # all M components working at t = 0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))      # sum over operational states 0…m


# -----------------------------------------------------------------------------
# 1.2  Standby Strategy
# -----------------------------------------------------------------------------

def reliability_standby(N: int, m: int, lam: float, t: float,
                         rho: float) -> float:
    """
    System reliability for the **Standby** redundancy strategy.

    N subsystems operate actively (rate λ each); m spares are in cold standby
    (rate 0).  When a subsystem fails (demand rate = N·λ), one spare is
    switched in: success with probability ρ (advance state), failure with
    probability 1–ρ (immediate system failure → absorbing state F).

    CTMC state indexing (Section 3.5.2):
      n = number of spares already used (0 … m: operational; m+1: F).

    Transition rates:
      Q[n, n+1]   = N·λ·ρ       for n = 0 … m–1   (successful switch)
      Q[n, m+1]   = N·λ·(1–ρ)   for n = 0 … m–1   (switch failure → F)
      Q[m, m+1]   = N·λ                             (last spare used; any fail → F)
      Q[n, n]     = –N·λ        for n = 0 … m      (total departure rate)

    Parameters
    ----------
    N   : number of subsystems.
    m   : number of cold-standby spares.
    lam : active-component failure rate (λ).
    t   : mission time.
    rho : switching success probability (ρ).

    Returns
    -------
    R(t) ∈ [0, 1] : system reliability at time t.
    """
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-N * lam * t)

    size = m + 2
    Q    = np.zeros((size, size))

    for n in range(m):                    # states with ≥ 1 spare remaining
        Q[n, n + 1] = N * lam * rho
        Q[n, m + 1] = N * lam * (1.0 - rho)
        Q[n, n]     = -N * lam

    # State m: no spares left; next failure is absorbing
    Q[m, m + 1] = N * lam
    Q[m, m]     = -N * lam

    P0    = np.zeros(size)
    P0[0] = 1.0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))


# -----------------------------------------------------------------------------
# 1.3  Mixed Strategy
# -----------------------------------------------------------------------------

def reliability_mixed(N: int, a: int, b: int, lam: float, t: float,
                       rho: float) -> float:
    """
    System reliability for the **Mixed** redundancy strategy.

    `a` spares start as active (rate λ each); `b = m–a` spares start in cold
    standby.  Active spares are consumed first (by spontaneous failure or by
    assignment to a failed subsystem).  Standby spares are activated only
    after all active spares are depleted, with switching probability ρ.

    Only REACHABLE (k, j) pairs form the state space (Section 3.5.3):
      Phase 1: k = a, a–1, …, 0  with  j = b   →  n = (a–k)        = 0 … a
      Phase 2: k = 0              with  j = b–1, …, 0 → n = a+(b–j) = a+1 … m
    Total transient states = m+1; absorbing state F at index m+1.

    Index formula: n = (a–k) + (b–j)  (valid only for reachable pairs).

    Transition rates (Section 3.5.3):
      Phase 1 (k > 0, j = b):
        Q[n, n+1] = k·λ + N·λ   (active-spare spontaneous failure + subsystem demand)
      Boundary (k = 0, j = b) → entering standby phase:
        Q[a, a+1] = N·λ·ρ
        Q[a, m+1] = N·λ·(1–ρ)
      Phase 2 (k = 0, j > 0):
        Q[n, n+1] = N·λ·ρ       (successful standby switch)
        Q[n, m+1] = N·λ·(1–ρ)  (switch failure → F)
      Last operational state (k = 0, j = 0):
        Q[m, m+1] = N·λ         (no spares; any demand → F)
      Diagonal: Q[n, n] = –(sum of off-diagonal rates in row n)

    Parameters
    ----------
    N   : number of subsystems.
    a   : number of active redundant spares (1 ≤ a ≤ m–1).
    b   : number of cold-standby spares (b = m–a ≥ 1).
    lam : component failure rate (λ).
    t   : mission time.
    rho : switching success probability for standby activation (ρ).

    Returns
    -------
    R(t) ∈ [0, 1] : system reliability at time t.
    """
    m = a + b
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-N * lam * t)

    # ── State space: m+1 transient states + 1 absorbing ───────────────────
    size = m + 2                          # indices 0 … m (transient) + m+1 (F)
    Q    = np.zeros((size, size))

    # ── Phase 1: n = 0 … a–1  (k = a, a–1, …, 1;  j = b) ────────────────
    # Both spontaneous active-spare failure (kλ) and subsystem demand (Nλ)
    # consume one active spare, so both advance index by 1.  Their rates add.
    for n in range(a):
        k             = a - n             # active spares remaining
        rate          = (k + N) * lam     # kλ (spontaneous) + Nλ (demand)
        Q[n, n + 1]   = rate
        Q[n, n]       = -rate

 #   # ── Boundary: n = a  (k = 0, j = b) – active pool exhausted ──────────
 #   # Next event is a standby switch attempt.
 #   Q[a, a + 1] = N * lam * rho
 #   Q[a, m + 1] = N * lam * (1.0 - rho)
 #   Q[a, a]     = -N * lam               # Nλρ + Nλ(1–ρ) = Nλ

    # ── Phase 2: n = a … m–1  (k = 0, j = b–1, …, 1) ─────────────────
    for n in range(a, m):
        Q[n, n + 1] = N * lam * rho
        Q[n, m + 1] = N * lam * (1.0 - rho)
        Q[n, n]     = -N * lam          # Nλρ + Nλ(1–ρ) = Nλ

    # ── Last operational state: n = m  (k = 0, j = 0) ────────────────────
    Q[m, m + 1] = N * lam
    Q[m, m]     = -N * lam

    P0    = np.zeros(size)
    P0[0] = 1.0                           # (k=a, j=b): no spares used yet

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:m + 1]))      # sum over transient states 0…m


# -----------------------------------------------------------------------------
# 1.4  K-Mixed Strategy
# -----------------------------------------------------------------------------

def reliability_kmixed(N: int, a: int, b: int, lam: float, t: float,
                        rho: float) -> float:
    """
    System reliability for the **K-Mixed** redundancy strategy.

    Extends the Mixed strategy: whenever an active spare is lost (either by
    spontaneous failure or by assignment to a failed subsystem), a replenishment
    attempt is made from the standby pool with success probability ρ.  This
    means the active pool can be partially replenished, making ALL (k, j)
    combinations reachable.

    Column-major state indexing (Section 3.5.4):
      n(k, j) = (a+1)·(b–j) + (a–k)
      k = 0, 1, …, a  (remaining active spares)
      j = 0, 1, …, b  (remaining standby spares)
    Total transient states S = (a+1)·(b+1); absorbing state F at index S.

    Transition rates from state (k, j) → index n:

      (A) Spontaneous active-spare failure  [only if k > 0; rate = k·λ]:
          j > 0 : → (k,   j–1)  at k·λ·ρ      (replenish success: standby replaces lost active)
                  → (k–1, j  )  at k·λ·(1–ρ)  (replenish failure: net loss of one active)
          j = 0 : → (k–1, j  )  at k·λ         (no standby to replenish)

      (B) Subsystem failure demand  [rate = N·λ]:
          k > 0, j > 0 : → (k,   j–1)  at N·λ·ρ      (assign + replenish success)
                         → (k–1, j  )  at N·λ·(1–ρ)  (assign + replenish failure)
          k > 0, j = 0 : → (k–1, j  )  at N·λ         (assign; no replenishment)
          k = 0, j > 0 : → (0,   j–1)  at N·λ·ρ       (direct standby activation: success)
                         → F           at N·λ·(1–ρ)   (activation failure → system failure)
          k = 0, j = 0 : → F           at N·λ          (no spares; immediate system failure)

      Diagonal: Q[n, n] = –(sum of all off-diagonal rates in row n).

    Multiple (k, j) → same target state paths exist, so rates are ACCUMULATED
    (+=) rather than assigned directly.

    Parameters
    ----------
    N   : number of subsystems.
    a   : initial number of active redundant spares (1 ≤ a ≤ m–1).
    b   : initial number of cold-standby spares (b = m–a ≥ 1).
    lam : component failure rate (λ).
    t   : mission time.
    rho : switching / replenishment success probability (ρ).

    Returns
    -------
    R(t) ∈ [0, 1] : system reliability at time t.
    """
    m = a + b
    if t <= 0.0:
        return 1.0
    if m == 0:
        return math.exp(-N * lam * t)

    S    = (a + 1) * (b + 1)             # total transient states
    size = S + 1                          # + absorbing failure state F
    Q    = np.zeros((size, size))
    F    = S                              # index of absorbing failure state

    def idx(k: int, j: int) -> int:
        """Column-major flat index for state (k remaining active, j remaining standby)."""
        return (a + 1) * (b - j) + (a - k)

    # ── Fill off-diagonal entries ──────────────────────────────────────────
    for j in range(b, -1, -1):
        for k in range(a, -1, -1):
            n = idx(k, j)

            # ── (A) Spontaneous failure of active spares ───────────────────
            if k > 0:
                active_fail = k * lam
                if j > 0:
                    # Standby available → attempt replenishment
                    Q[n, idx(k,     j - 1)] += active_fail * rho        # success: k net unchanged, j–1
                    Q[n, idx(k - 1, j    )] += active_fail * (1.0 - rho)# failure: k–1, j unchanged
                else:
                    # No standby → active is simply lost
                    Q[n, idx(k - 1, j)] += active_fail

            # ── (B) Subsystem failure demand ───────────────────────────────
            demand = N * lam

            if k > 0:
                # Active spare available to assign to failed subsystem
                if j > 0:
                    # After assignment, attempt replenishment from standby
                    Q[n, idx(k,     j - 1)] += demand * rho        # assign + replenish: net k, j–1
                    Q[n, idx(k - 1, j    )] += demand * (1.0 - rho)# assign + fail: net k–1, j
                else:
                    # Assign active; no standby to replenish
                    Q[n, idx(k - 1, j)] += demand

            elif j > 0:
                # No active spares; attempt direct standby activation & assignment
                Q[n, idx(0, j - 1)] += demand * rho       # success: standby assigned, j–1
                Q[n, F]             += demand * (1.0 - rho)# activation failure → system fails

            else:
                # k = 0, j = 0: no spares at all; any demand → system failure
                Q[n, F] += demand

    # ── Diagonal: negative row sum ─────────────────────────────────────────
    for n in range(S):
        Q[n, n] = -np.sum(Q[n, :])      # ensures each row sums to 0
    # Q[F, F] = 0 (absorbing; already zero by initialisation)

    P0    = np.zeros(size)
    P0[0] = 1.0                          # idx(a, b) = 0: full spare pool at t=0

    Pt = _solve_ctmc(Q, P0, t)
    return float(np.sum(Pt[:S]))         # sum over all transient states 0…S–1


# =============================================================================
# Section 2 – Fitness Function
# =============================================================================

#: Large penalty multiplier for constraint violations.
#: Should be >> 1 so that any infeasible solution is dominated by feasible ones.
_PENALTY_M = 1.0e9


def compute_reliability(solution: list, N: int, lam: float, t: float,
                         rho: float) -> float:
    """
    Compute system reliability for a given solution triplet [m, s, a].

    Returns -inf for invalid or degenerate solutions.
    """
    m, s, a = int(solution[0]), int(solution[1]), int(solution[2])

    if s == 0:                            # Active
        return reliability_active(N, m, lam, t)

    if s == 1:                            # Standby
        return reliability_standby(N, m, lam, t, rho)

    if s in (2, 3):                       # Mixed or K-Mixed
        if not (1 <= a <= m - 1):
            return -math.inf              # infeasible: a must be in (1, m–1)
        b = m - a
        if s == 2:
            return reliability_mixed(N, a, b, lam, t, rho)
        else:
            return reliability_kmixed(N, a, b, lam, t, rho)

    return -math.inf                      # unknown strategy


def fitness(solution: list, N: int, lam: float, t: float,
            rho: float, constraints: dict) -> float:
    """
    Penalised fitness for a candidate solution [m, s, a].

    Fitness = R(t)  –  M · Σ max(0, resource_usage – limit)

    where M = 1e9 is a large penalty constant that ensures any infeasible
    solution has lower fitness than any feasible one.

    Resource constraints (from `constraints` dict):
      - Cost   : 'c' (per spare), 'C' (total max)
      - Weight : 'w' (per spare), 'W' (total max)
      - Volume : 'v' (per spare), 'V' (total max)
      - Power  : 'p' (per active component), 'P' (total max)

    For cost, weight, and volume the usage is proportional to M = N + m
    (total components in the system).  For power, only active components
    (N subsystems + active spares) consume power.

    Parameters
    ----------
    solution    : [m, s, a] candidate solution.
    N           : number of subsystems.
    lam         : component failure rate.
    t           : mission time.
    rho         : switching success probability.
    constraints : dict of resource parameters (see above).

    Returns
    -------
    Penalised fitness value (float).  Higher is better.
    """
    m, s, a = int(solution[0]), int(solution[1]), int(solution[2])
    M_total  = N + m                      # total number of components

    # Active spares (consume power while operating)
    if s == 0:
        active_spares = m
    elif s == 1:
        active_spares = 0
    else:                                 # s ∈ {2, 3}
        active_spares = a

    # ── Constraint penalty ─────────────────────────────────────────────────
    violation = 0.0
    for res_key, max_key in [('c', 'C'), ('w', 'W'), ('v', 'V')]:
        if res_key in constraints and max_key in constraints:
            usage = M_total * constraints[res_key]
            limit = constraints[max_key]
            if usage > limit:
                violation += usage - limit

    if 'p' in constraints and 'P' in constraints:
        power_usage = (N + active_spares) * constraints['p']
        if power_usage > constraints['P']:
            violation += power_usage - constraints['P']

    R = compute_reliability(solution, N, lam, t, rho)
    if R == -math.inf:
        return -math.inf

    return R - _PENALTY_M * violation


# =============================================================================
# Section 3 – Solution Repair
# =============================================================================

def repair(solution: list, max_m: int) -> list:
    """
    Enforce strategy-consistency constraints on a candidate solution.

    Rules:
      - m is clamped to [0, max_m].
      - s is clamped to {0, 1, 2, 3}.
      - Pure strategies (s ∈ {0, 1}): a is set to 0.
      - Mixed strategies (s ∈ {2, 3}) with m ≥ 2: a is clamped to [1, m–1].
      - Mixed strategies with m < 2: downgraded to a random pure strategy.

    Parameters
    ----------
    solution : [m, s, a] list (modified in place and returned).
    max_m    : resource-derived upper bound on m.

    Returns
    -------
    Repaired [m, s, a] list.
    """
    m, s, a = int(solution[0]), int(solution[1]), int(solution[2])

    m = max(0, min(max_m, m))
    s = max(0, min(3, s))

    if s in (2, 3):
        if m < 2:
            # Cannot have a ∈ [1, m–1] with m < 2; downgrade to pure strategy
            s = random.randint(0, 1)
            a = 0
        else:
            a = max(1, min(m - 1, a))
    else:
        a = 0

    return [m, s, a]


def _random_individual(max_m: int) -> list:
    """Generate a uniformly random feasible individual."""
    m = random.randint(0, max_m)
    s = random.randint(0, 3)
    if s in (2, 3) and m >= 2:
        a = random.randint(1, m - 1)
    else:
        a = 0
    return repair([m, s, a], max_m)


def _compute_max_m(N: int, constraints: dict) -> int:
    """
    Estimate the maximum feasible value of m from the tightest resource bound.

    Uses floor(limit / per_unit) – N as a conservative upper bound.
    Falls back to 80 if no binding resource is specified.
    """
    bounds = []
    for res_key, max_key in [('c', 'C'), ('w', 'W'), ('v', 'V')]:
        if res_key in constraints and max_key in constraints:
            per = constraints[res_key]
            if per > 0:
                bounds.append(int(constraints[max_key] / per) - N)
    if 'p' in constraints and 'P' in constraints:
        per = constraints['p']
        if per > 0:
            bounds.append(int(constraints['P'] / per) - N)

    max_m = max(0, min(bounds) if bounds else 80)
    return max_m


# =============================================================================
# Section 4 – Simulated Annealing Local Search
# =============================================================================

def sa_refine(solution: list, N: int, lam: float, t: float, rho: float,
              constraints: dict, max_m: int,
              T0: float = 100.0, alpha: float = 0.95,
              T_min: float = 0.1, inner_loop: int = 10,
              max_attempts: int = 50) -> tuple:
    """
    Refine a solution using Simulated Annealing (SA) local search.

    SA parameters (Section 3.7.2):
      T₀ = 100   – initial temperature.
      α  = 0.95  – geometric cooling factor.
      T_min = 0.1 – stopping temperature.
      inner_loop = 10 – neighbour evaluations per temperature level.

    Neighbourhood (one gene perturbed per step, chosen with prob 1/3 each):
      m : ±1, clamped to [0, max_m].
      s : resampled uniformly from {0, 1, 2, 3}.
      a : ±1, only if s ∈ {2, 3}; clamped to [1, m–1].
    Invalid neighbours are rejected and regenerated (up to `max_attempts`).

    Acceptance (Metropolis criterion):
      Δf > 0         → always accept (improvement).
      Δf ≤ 0         → accept with probability exp(Δf / T).

    Returns the best solution found only if it improves upon the input.

    Parameters
    ----------
    solution     : initial [m, s, a] triplet.
    N, lam, t, rho : system parameters.
    constraints  : resource constraint dict.
    max_m        : upper bound on m.
    T0, alpha, T_min, inner_loop, max_attempts : SA hyper-parameters.

    Returns
    -------
    (best_solution, best_fitness) tuple.
    """
    current     = list(solution)
    current_fit = fitness(current, N, lam, t, rho, constraints)
    best        = current[:]
    best_fit    = current_fit
    T           = T0

    while T >= T_min:
        for _ in range(inner_loop):
            # ── Generate a valid neighbour ─────────────────────────────────
            neighbour = None
            for _attempt in range(max_attempts):
                cand = current[:]
                gene = random.randint(0, 2)   # 0→m, 1→s, 2→a

                if gene == 0:
                    cand[0] = max(0, min(max_m, cand[0] + random.choice((-1, 1))))
                elif gene == 1:
                    cand[1] = random.randint(0, 3)
                else:                         # gene == 2
                    if cand[1] not in (2, 3):
                        continue              # a perturbation irrelevant for pure strategies
                    new_a = cand[2] + random.choice((-1, 1))
                    if not (1 <= new_a <= cand[0] - 1):
                        continue              # out of feasible range
                    cand[2] = new_a

                cand      = repair(cand, max_m)
                cand_fit  = fitness(cand, N, lam, t, rho, constraints)
                if cand_fit > -math.inf:
                    neighbour     = cand
                    neighbour_fit = cand_fit
                    break

            if neighbour is None:
                continue                      # no valid neighbour found

            # ── Metropolis acceptance ──────────────────────────────────────
            delta = neighbour_fit - current_fit
            if delta > 0 or random.random() < math.exp(delta / T):
                current     = neighbour
                current_fit = neighbour_fit
                if current_fit > best_fit:
                    best     = current[:]
                    best_fit = current_fit

        T *= alpha                            # geometric cooling

    # Return improvement only; otherwise keep the original
    if best_fit > fitness(solution, N, lam, t, rho, constraints):
        return best, best_fit
    return solution[:], fitness(solution, N, lam, t, rho, constraints)


# =============================================================================
# Section 5 – Hybrid GA-SA Optimisation
# =============================================================================

def hybrid_ga_sa(N: int, lam: float, t: float, rho: float,
                 constraints: dict,
                 pop_size: int   = 50,
                 num_gens: int   = 100,
                 cross_prob: float = 0.65,
                 mut_prob: float  = 0.10,
                 sa_freq: int    = 4) -> list:
    """
    Hybrid Genetic Algorithm – Simulated Annealing (GA-SA) for S-RAP.

    Optimises the shared spare-pool allocation [m, s, a] to maximise
    system reliability subject to resource constraints.

    GA operators (Section 3.7.1):
      Initialisation  : random feasible population of size `pop_size`.
      Elitism         : top 10% of individuals copied to next generation.
      Selection       : binary tournament (size 3) for two parents.
      Crossover       : single-point after gene 1 or 2, with probability
                        `cross_prob`; offspring repaired for consistency.
      Mutation        : one gene perturbed per offspring with probability
                        `mut_prob`; same rules as SA neighbourhood.

    SA integration (Section 3.7.2):
      Applied to elite individuals every `sa_freq` generations.

    Parameters
    ----------
    N, lam, t, rho : system parameters.
    constraints    : resource constraint dict.
    pop_size       : population size (default 50).
    num_gens       : number of generations (default 100).
    cross_prob     : crossover probability (default 0.65).
    mut_prob       : mutation probability (default 0.10).
    sa_freq        : SA application interval in generations (default 10).

    Returns
    -------
    Best [m, s, a] triplet found.
    """
    pop_size  = int(pop_size)
    num_gens  = int(num_gens)
    sa_freq   = int(sa_freq)
    max_m     = _compute_max_m(N, constraints)

    if pop_size < 4:
        raise ValueError("pop_size must be at least 4.")

    # ── 1. Initialisation ──────────────────────────────────────────────────
    population = [_random_individual(max_m) for _ in range(pop_size)]

    # ── 2. Generational loop ───────────────────────────────────────────────
    for gen in range(num_gens):

        # Evaluate fitness for entire population
        fits = [fitness(ind, N, lam, t, rho, constraints) for ind in population]

        # 2a. Elitism: preserve top 10%
        elite_count = max(1, int(0.10 * pop_size))
        elite_idx   = sorted(range(pop_size), key=lambda i: fits[i], reverse=True)[:elite_count]
        elites      = [population[i][:] for i in elite_idx]

        # 2b. Periodic SA local search on elites
        if gen > 0 and gen % sa_freq == 0:
            for i, elite in enumerate(elites):
                refined, _ = sa_refine(elite, N, lam, t, rho, constraints, max_m)
                elites[i]  = refined

        # 2c. Build next generation starting from elites
        new_pop = [e[:] for e in elites]

        while len(new_pop) < pop_size:
            # Tournament selection (size 3) for two parents
            p1 = max(random.sample(population, 3),
                     key=lambda x: fitness(x, N, lam, t, rho, constraints))
            p2 = max(random.sample(population, 3),
                     key=lambda x: fitness(x, N, lam, t, rho, constraints))

            # Single-point crossover at position 1 or 2
            if random.random() < cross_prob:
                split  = random.randint(1, 2)
                child  = p1[:split] + p2[split:]
            else:
                child  = (p1 if random.random() < 0.5 else p2)[:]

            # Mutation: perturb exactly one gene
            if random.random() < mut_prob:
                gene = random.randint(0, 2)
                if gene == 0:
                    child[0] = max(0, min(max_m, child[0] + random.choice((-1, 1))))
                elif gene == 1:
                    child[1] = random.randint(0, 3)
                else:
                    if child[1] in (2, 3) and child[0] >= 2:
                        new_a   = child[2] + random.choice((-1, 1))
                        child[2] = max(1, min(child[0] - 1, new_a))

            new_pop.append(repair(child, max_m))

        population = new_pop

    # ── 3. Return best individual from final population ────────────────────
    fits    = [fitness(ind, N, lam, t, rho, constraints) for ind in population]
    best_i  = int(np.argmax(fits))
    return population[best_i]


# =============================================================================
# Section 6 – Bayesian Optimisation for GA Hyper-parameter Tuning
# =============================================================================
#
# Overview (Section 3.7.3)
# ------------------------
# Bayesian Optimisation (BO) treats the average system reliability produced
# by hybrid_ga_sa() as a black-box objective f(θ) over the hyper-parameter
# space θ = (pop_size, num_gens, cross_prob, mut_prob).  A Gaussian Process
# (GP) surrogate is fitted to the observed (θ, f(θ)) pairs and an acquisition
# function – Expected Improvement (EI) – is maximised to propose the next
# evaluation point, balancing exploration vs. exploitation.
#
# Protocol (as per manuscript):
#   • 10 initial random samples (Latin-Hypercube-style spacing).
#   • 50 BO iterations, each evaluating one new hyper-parameter configuration.
#   • Each evaluation averages `BO_REPLICATES` (default 3) independent GA-SA
#     runs to reduce stochastic noise.
#   • Total GA-SA evaluations: (10 + 50) × 3 = 180.
#
# GP surrogate
# ------------
# An RBF (squared-exponential) kernel with a single length-scale per
# dimension is used.  The kernel matrix is:
#   K_ij = exp( –½ · ||θ_i – θ_j||² / ℓ² )
# where ℓ is the length-scale (set to 1.0 after inputs are normalised to
# [0, 1]).  A noise term σ²_n·I is added for numerical stability.
# Predictive mean and variance at a new point θ* are:
#   μ(θ*)  = k*ᵀ (K + σ²_n I)⁻¹ y
#   σ²(θ*) = k(θ*,θ*) – k*ᵀ (K + σ²_n I)⁻¹ k*
#
# Expected Improvement acquisition
# ---------------------------------
#   EI(θ) = (μ(θ) – f_best – ξ) · Φ(Z) + σ(θ) · φ(Z)
#   where Z = (μ(θ) – f_best – ξ) / σ(θ),  ξ = 0.01 (exploration jitter),
#   Φ = standard normal CDF,  φ = standard normal PDF.
# =============================================================================

# ── Internal constants ────────────────────────────────────────────────────────
_BO_NOISE      = 1e-6    # GP observation noise σ²_n (jitter for stability)
_BO_EI_XI      = 0.01    # Exploration–exploitation trade-off ξ in EI
_BO_N_CANDS    = 500     # Random candidates evaluated per BO iteration


def _normalise(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Scale each column of X from [lo, hi] to [0, 1]."""
    return (X - lo) / (hi - lo + 1e-12)


def _rbf_kernel(X1: np.ndarray, X2: np.ndarray,
                length_scale: float = 1.0) -> np.ndarray:
    """
    Squared-exponential (RBF) kernel matrix between rows of X1 and X2.

    K[i, j] = exp( –½ · ||X1[i] – X2[j]||² / ℓ² )

    Parameters
    ----------
    X1, X2       : 2-D arrays of shape (n1, d) and (n2, d).
    length_scale : kernel length-scale ℓ (applied after normalisation to [0,1]).

    Returns
    -------
    K : (n1 × n2) kernel matrix.
    """
    # Efficient computation via ||a-b||² = ||a||² + ||b||² - 2 a·bᵀ
    sq1 = np.sum(X1 ** 2, axis=1, keepdims=True)   # (n1, 1)
    sq2 = np.sum(X2 ** 2, axis=1, keepdims=True)   # (n2, 1)
    sq_dist = sq1 + sq2.T - 2.0 * (X1 @ X2.T)
    sq_dist = np.maximum(sq_dist, 0.0)              # numerical safety
    return np.exp(-0.5 * sq_dist / length_scale ** 2)


def _gp_predict(X_train: np.ndarray, y_train: np.ndarray,
                X_new: np.ndarray) -> tuple:
    """
    Gaussian Process posterior mean and standard deviation at X_new.

    Uses a unit-length-scale RBF kernel (inputs assumed pre-normalised to
    [0, 1]) with a small noise term for numerical stability.

    Parameters
    ----------
    X_train : (n × d) normalised training inputs.
    y_train : (n,)   observed objective values.
    X_new   : (m × d) normalised query points.

    Returns
    -------
    mu    : (m,) posterior predictive mean.
    sigma : (m,) posterior predictive standard deviation (≥ 0).
    """
    n = X_train.shape[0]

    K     = _rbf_kernel(X_train, X_train) + _BO_NOISE * np.eye(n)
    k_new = _rbf_kernel(X_new,   X_train)               # (m × n)

    # Cholesky for numerical stability; fall back to direct inverse if needed
    try:
        L      = np.linalg.cholesky(K)
        alpha  = np.linalg.solve(L.T, np.linalg.solve(L, y_train))  # K⁻¹ y
        v      = np.linalg.solve(L, k_new.T)                         # (n × m)
        mu     = k_new @ alpha
        var    = 1.0 - np.sum(v ** 2, axis=0)
    except np.linalg.LinAlgError:
        # Fallback: add more jitter and use direct inversion
        K     += 1e-4 * np.eye(n)
        K_inv  = np.linalg.inv(K)
        mu     = k_new @ K_inv @ y_train
        var    = 1.0 - np.sum((k_new @ K_inv) * k_new, axis=1)

    sigma = np.sqrt(np.maximum(var, 0.0))
    return mu, sigma


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray,
                           f_best: float, xi: float = _BO_EI_XI) -> np.ndarray:
    """
    Expected Improvement acquisition function (maximisation).

    EI(θ) = (μ – f_best – ξ) · Φ(Z) + σ · φ(Z)
    where Z = (μ – f_best – ξ) / σ.

    EI is set to 0 where σ ≈ 0 (no uncertainty → no improvement possible).

    Parameters
    ----------
    mu, sigma : GP posterior mean and std at candidate points.
    f_best    : best objective value observed so far.
    xi        : exploration jitter (default 0.01).

    Returns
    -------
    ei : (n,) Expected Improvement values (≥ 0).
    """
    ei    = np.zeros_like(mu)
    valid = sigma > 1e-8
    Z     = (mu[valid] - f_best - xi) / sigma[valid]
    ei[valid] = (mu[valid] - f_best - xi) * norm.cdf(Z) + sigma[valid] * norm.pdf(Z)
    return np.maximum(ei, 0.0)


def _latin_hypercube(n_samples: int, bounds: dict,
                     param_names: list) -> np.ndarray:
    """
    Generate `n_samples` points using a simple Latin Hypercube scheme.

    Each dimension is divided into `n_samples` equal intervals; one point is
    drawn uniformly at random from each interval, then the columns are
    independently shuffled.  This gives better space-filling coverage than
    pure random sampling.

    Parameters
    ----------
    n_samples   : number of sample points.
    bounds      : dict mapping param name → (lo, hi).
    param_names : ordered list of parameter names.

    Returns
    -------
    X : (n_samples × d) array in the original (un-normalised) parameter space.
    """
    d = len(param_names)
    X = np.zeros((n_samples, d))
    for col, name in enumerate(param_names):
        lo, hi   = bounds[name]
        intervals = np.linspace(lo, hi, n_samples + 1)
        points    = np.array([
            random.uniform(intervals[i], intervals[i + 1])
            for i in range(n_samples)
        ])
        random.shuffle(points)
        X[:, col] = points
    return X


def _decode_params(x: np.ndarray, param_names: list) -> dict:
    """
    Convert a raw parameter vector to a typed dict suitable for hybrid_ga_sa().

    pop_size and num_gens are rounded to the nearest integer; probabilities
    are clipped to (0, 1).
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
                           n_init: int  = 10,
                           n_iter: int  = 50,
                           replicates: int = 3,
                           verbose: bool = True) -> dict:
    """
    Bayesian Optimisation (BO) for tuning GA-SA hyper-parameters.

    Tunes the four GA hyper-parameters that most influence solution quality
    and computation time (Section 3.7.3):
      - pop_size   : population size.
      - num_gens   : number of generations.
      - cross_prob : crossover probability.
      - mut_prob   : mutation probability.

    The objective f(θ) is the average system reliability (fitness) returned
    by `hybrid_ga_sa()` over `replicates` independent runs with parameter
    vector θ.  Averaging reduces stochastic noise from the GA-SA.

    Protocol (manuscript Section 3.7.3):
      1. Draw `n_init` initial configurations via Latin Hypercube Sampling.
      2. For each of `n_iter` iterations:
         a. Fit a GP surrogate to all observed (θ, f(θ)) pairs.
         b. Maximise Expected Improvement over `_BO_N_CANDS` random candidates.
         c. Evaluate f at the chosen candidate (averaged over `replicates` runs).
         d. Update the observation set.
      3. Return the configuration θ* with the highest observed f(θ).

    Parameters
    ----------
    N, lam, t, rho : system parameters (passed directly to hybrid_ga_sa).
    constraints    : resource constraint dict.
    param_bounds   : dict mapping param name → (lo, hi).
                     Example (defaults from manuscript):
                       {'pop_size':   (20, 200),
                        'num_gens':   (50, 500),
                        'cross_prob': (0.50, 0.90),
                        'mut_prob':   (0.01, 0.20)}
    n_init         : number of initial LHS samples (default 10).
    n_iter         : number of BO iterations      (default 50).
    replicates     : GA-SA runs averaged per evaluation (default 3).
    verbose        : if True, print progress after each evaluation.

    Returns
    -------
    best_params : dict of tuned GA hyper-parameters ready to pass to
                  hybrid_ga_sa() via **best_params.
    """
    param_names = list(param_bounds.keys())
    d           = len(param_names)
    lo          = np.array([param_bounds[p][0] for p in param_names], dtype=float)
    hi          = np.array([param_bounds[p][1] for p in param_names], dtype=float)

    # ── Helper: evaluate objective at one raw parameter vector ───────────────
    def _evaluate(x: np.ndarray) -> float:
        """Run `replicates` GA-SA trials and return the mean fitness."""
        params = _decode_params(x, param_names)
        scores = []
        for _ in range(replicates):
            sol   = hybrid_ga_sa(N, lam, t, rho, constraints, **params)
            scores.append(fitness(sol, N, lam, t, rho, constraints))
        return float(np.mean(scores))

    # ── Phase 1: Latin Hypercube initialisation ───────────────────────────────
    if verbose:
        print(f"  [BO] Initialisation: {n_init} Latin Hypercube samples "
              f"({replicates} replicates each) ...")

    X_raw = _latin_hypercube(n_init, param_bounds, param_names)  # (n_init × d)
    y     = np.array([_evaluate(X_raw[i]) for i in range(n_init)])

    if verbose:
        best_so_far = float(np.max(y))
        print(f"  [BO] Init complete. Best reliability so far: {best_so_far:.6f}")

    # Normalise training inputs to [0, 1] for the GP
    X_norm = _normalise(X_raw, lo, hi)   # kept in sync with X_raw

    # ── Phase 2: BO iterations ────────────────────────────────────────────────
    for it in range(1, n_iter + 1):
        f_best = float(np.max(y))

        # Fit GP and propose next point via EI maximisation
        cands_raw  = np.random.uniform(lo, hi, size=(_BO_N_CANDS, d))
        cands_norm = _normalise(cands_raw, lo, hi)

        mu, sigma = _gp_predict(X_norm, y, cands_norm)
        ei        = _expected_improvement(mu, sigma, f_best)

        best_cand_idx = int(np.argmax(ei))
        x_new_raw     = cands_raw[best_cand_idx]
        x_new_norm    = cands_norm[best_cand_idx]

        # Evaluate the selected candidate
        y_new = _evaluate(x_new_raw)

        # Update observation sets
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

    # ── Return the configuration with the highest observed objective ──────────
    best_idx    = int(np.argmax(y))
    best_params = _decode_params(X_raw[best_idx], param_names)

    if verbose:
        print(f"\n  [BO] Tuning complete.")
        print(f"  [BO] Best reliability  : {float(np.max(y)):.6f}")
        print(f"  [BO] Best parameters   : {best_params}")

    return best_params


# =============================================================================
# Section 7 – Problem Configuration
# =============================================================================

# ── System parameters ─────────────────────────────────────────────────────────
SYSTEM_CONFIG = {
    "N"      : 5,         # Number of subsystems (series structure)
    "lam"    : 0.005,     # Component failure rate λ  [failures / time unit]
    "t"      : 100,       # Mission time              [time units]
    "rho"    : 0.95,      # Switching success probability ρ
}

# ── Resource constraints ──────────────────────────────────────────────────────
# Per-unit and total-maximum values for cost, weight, volume, and power.
# Adjust to match the specific problem instance.
CONSTRAINTS = {
    "c" : 20,   "C" : 200,    # Cost   : 20 per component, max total 200
    "w" : 5,    "W" : 100,    # Weight : 5  per component, max total 100
    "v" : 5,    "V" : 100,    # Volume : 5  per component, max total 100
    "p" : 2,    "P" : 50,     # Power  : 2  per active component, max total 50
}

# ── GA-SA default hyper-parameters ───────────────────────────────────────────
# Used directly when USE_BO = False, and as a fallback if BO fails.
GA_PARAMS = {
    "pop_size"   : 50,     # population size
    "num_gens"   : 100,    # number of generations
    "cross_prob" : 0.65,   # crossover probability
    "mut_prob"   : 0.10,   # mutation probability
    "sa_freq"    : 10,     # SA trigger interval (generations)
}

# ── Bayesian Optimisation configuration ───────────────────────────────────────
BO_CONFIG = {
    # Set to True to tune GA hyper-parameters before the final optimisation run.
    # Set to False to use GA_PARAMS directly (faster, no BO overhead).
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
    "n_init"    : 10,   # LHS initial samples
    "n_iter"    : 50,   # BO iterations after initialisation
    "replicates": 3,    # GA-SA runs averaged per BO evaluation (noise reduction)
    "verbose"   : True, # print BO progress to console
}


# =============================================================================
# Section 8 – Main Entry Point
# =============================================================================

def main() -> None:
    """
    Run the S-RAP optimisation and print results.

    Workflow
    --------
    1. [Optional] If BO_CONFIG['USE_BO'] is True, run Bayesian Optimisation
       to tune pop_size, num_gens, cross_prob, and mut_prob.  The protocol
       follows the manuscript (Section 3.7.3): 10 Latin Hypercube initial
       samples + 50 BO iterations, each averaging 3 GA-SA replicates.
    2. Run the final Hybrid GA-SA with the selected (tuned or default) params.
    3. Decode and display the best [m, s, a] solution, system reliability,
       and total execution time.
    """
    strategy_names = {0: "Active", 1: "Standby", 2: "Mixed", 3: "K-Mixed"}

    N   = SYSTEM_CONFIG["N"]
    lam = SYSTEM_CONFIG["lam"]
    t   = SYSTEM_CONFIG["t"]
    rho = SYSTEM_CONFIG["rho"]

    print("=" * 60)
    print("  S-RAP: Shared Redundancy Allocation Problem")
    print("=" * 60)
    print(f"  System : N={N} subsystems, λ={lam}, t={t}, ρ={rho}")

    t_start = time.perf_counter()

    # ── Step 1: hyper-parameter selection ────────────────────────────────────
    if BO_CONFIG["USE_BO"]:
        print("-" * 60)
        print("  Phase 1 – Bayesian Optimisation for GA parameter tuning")
        print(f"            {BO_CONFIG['n_init']} init samples + "
              f"{BO_CONFIG['n_iter']} iterations × "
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

    # ── Step 2: final GA-SA run ───────────────────────────────────────────────
    print("-" * 60)
    print("  Phase 2 – Final Hybrid GA-SA optimisation")
    print(f"            pop={ga_params['pop_size']}, "
          f"gens={ga_params['num_gens']}, "
          f"pc={ga_params['cross_prob']:.3f}, "
          f"pm={ga_params['mut_prob']:.3f}, "
          f"sa_freq={ga_params['sa_freq']}")
    print("-" * 60)

    best = hybrid_ga_sa(N, lam, t, rho, CONSTRAINTS, **ga_params)

    elapsed = time.perf_counter() - t_start

    # ── Step 3: results ───────────────────────────────────────────────────────
    m, s, a = best
    R = compute_reliability(best, N, lam, t, rho)

    print(f"  Result  : m={m}, s={s} ({strategy_names.get(s, '?')}), a={a}")
    print(f"  Reliability R(t) = {R:.6f}")
    print(f"  Fitness          = {fitness(best, N, lam, t, rho, CONSTRAINTS):.6f}")
    print(f"  Total time       = {elapsed:.3f} s")
    print("=" * 60)


if __name__ == "__main__":
    main()
