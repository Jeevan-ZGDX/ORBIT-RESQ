"""Ground station antenna contact scheduling engine.

Provides:
- Exact Google OR-Tools CP-SAT selective-TSP circuit formulation (`exact_cpsat`)
  with weighted_dp warm-starting and per-satellite daily fairness caps
- Weighted Interval Scheduling DP (`weighted_dp`) with worst-case slew bounds
- Greedy Earliest Finish Time (`greedy_eft`) & Value Density (`greedy_value_density`)
- Exact Branch-and-Bound (`exact_branch_and_bound`)
"""

from __future__ import annotations

import bisect
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional, Sequence

from ortools.sat.python import cp_model

from spaceops.astrodynamics.passes import PassEvent
from spaceops.ground_station.antenna import (
    AntennaConfig,
    compute_slew_time_s,
    conservative_worst_case_slew_s,
)
from spaceops.ground_station.value import ValueModelConfig, evaluate_pass_value

VALUE_SCALE = 1000


@dataclass(frozen=True)
class FairnessConfig:
    max_contacts_per_satellite_per_day: Optional[int] = None


@dataclass(frozen=True)
class CpSatConfig:
    time_limit_s: float = 30.0
    num_search_workers: int = 4


@dataclass
class Contact:
    pass_event: PassEvent
    aos_epoch_s: float
    los_epoch_s: float
    value: float
    index: int = 0

    @property
    def satellite_name(self) -> str:
        return self.pass_event.satellite_name

    @property
    def norad_id(self) -> int:
        return self.pass_event.norad_id

    @property
    def duration_s(self) -> float:
        return self.pass_event.duration_s

    @property
    def max_elevation_deg(self) -> float:
        return self.pass_event.max_elevation_deg


@dataclass
class ScheduleResult:
    algorithm: str
    scheduled_contacts: list[Contact]
    total_value: float
    total_contact_seconds: float
    antenna_utilization_pct: float
    distinct_satellites_served: int
    wall_clock_s: float
    proved_optimal: bool = False
    optimality_gap_pct: float = 0.0


def convert_passes_to_contacts(
    passes: Sequence[PassEvent],
    antenna: AntennaConfig = AntennaConfig(),
    value_config: ValueModelConfig = ValueModelConfig(),
) -> list[Contact]:
    contacts = []
    for idx, p in enumerate(passes):
        if p.duration_s < antenna.min_contact_duration_s:
            continue
        val = evaluate_pass_value(p, value_config)
        contacts.append(
            Contact(
                pass_event=p,
                aos_epoch_s=p.aos.timestamp(),
                los_epoch_s=p.los.timestamp(),
                value=val,
                index=idx,
            )
        )
    contacts.sort(key=lambda c: c.aos_epoch_s)
    for i, c in enumerate(contacts):
        c.index = i
    return contacts


def required_slew_s(c1: Contact, c2: Contact, antenna: AntennaConfig) -> float:
    return compute_slew_time_s(
        los_az_deg=c1.pass_event.los_azimuth_deg,
        los_el_deg=10.0,
        next_aos_az_deg=c2.pass_event.aos_azimuth_deg,
        next_aos_el_deg=10.0,
        config=antenna,
    )


def is_slew_feasible(c1: Contact, c2: Contact, antenna: AntennaConfig) -> bool:
    """Verifies physical feasibility: LOS(c1) + slew_time(c1, c2) <= AOS(c2)."""
    return c1.los_epoch_s + required_slew_s(c1, c2, antenna) <= c2.aos_epoch_s


def _make_result(
    algorithm: str,
    scheduled: list[Contact],
    horizon_seconds: float,
    wall_clock_s: float,
    proved_optimal: bool = False,
) -> ScheduleResult:
    tot_val = sum(c.value for c in scheduled)
    tot_sec = sum(c.duration_s for c in scheduled)
    util = (tot_sec / max(1.0, horizon_seconds)) * 100.0
    sats = len({c.norad_id for c in scheduled})
    return ScheduleResult(
        algorithm=algorithm,
        scheduled_contacts=scheduled,
        total_value=round(tot_val, 2),
        total_contact_seconds=round(tot_sec, 1),
        antenna_utilization_pct=round(util, 2),
        distinct_satellites_served=sats,
        wall_clock_s=round(wall_clock_s, 4),
        proved_optimal=proved_optimal,
    )


def greedy_eft(
    contacts: Sequence[Contact],
    antenna: AntennaConfig,
    horizon_seconds: float = 86400.0,
    fairness: FairnessConfig = FairnessConfig(),
) -> ScheduleResult:
    """Earliest-Finish-Time greedy heuristic."""
    t_start = time.perf_counter()
    ordered = sorted(contacts, key=lambda c: c.los_epoch_s)
    cap = fairness.max_contacts_per_satellite_per_day
    sat_counts: dict[int, int] = defaultdict(int)
    scheduled: list[Contact] = []

    for c in ordered:
        if cap is not None and sat_counts[c.norad_id] >= cap:
            continue
        if not scheduled or is_slew_feasible(scheduled[-1], c, antenna):
            scheduled.append(c)
            sat_counts[c.norad_id] += 1

    scheduled.sort(key=lambda c: c.aos_epoch_s)
    return _make_result("greedy_eft", scheduled, horizon_seconds, time.perf_counter() - t_start)


def greedy_value_density(
    contacts: Sequence[Contact],
    antenna: AntennaConfig,
    horizon_seconds: float = 86400.0,
    fairness: FairnessConfig = FairnessConfig(),
) -> ScheduleResult:
    """Greedy by value per unit of occupied antenna time (value / duration)."""
    t_start = time.perf_counter()
    ranked = sorted(contacts, key=lambda c: c.value / max(1.0, c.duration_s), reverse=True)
    cap = fairness.max_contacts_per_satellite_per_day
    sat_counts: dict[int, int] = defaultdict(int)
    scheduled: list[Contact] = []
    aos_keys: list[float] = []

    for c in ranked:
        if cap is not None and sat_counts[c.norad_id] >= cap:
            continue
        pos = bisect.bisect_left(aos_keys, c.aos_epoch_s)
        prev_c = scheduled[pos - 1] if pos > 0 else None
        next_c = scheduled[pos] if pos < len(scheduled) else None
        if prev_c is not None and not is_slew_feasible(prev_c, c, antenna):
            continue
        if next_c is not None and not is_slew_feasible(c, next_c, antenna):
            continue
        scheduled.insert(pos, c)
        aos_keys.insert(pos, c.aos_epoch_s)
        sat_counts[c.norad_id] += 1

    return _make_result("greedy_value_density", scheduled, horizon_seconds, time.perf_counter() - t_start)


def _last_compatible_indices(ordered: list[Contact], min_gap_s: float) -> list[int]:
    p: list[int] = []
    for j in range(len(ordered)):
        lo, hi = 0, j - 1
        best = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if ordered[mid].los_epoch_s + min_gap_s <= ordered[j].aos_epoch_s:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        p.append(best)
    return p


def _dp_unconstrained(ordered: list[Contact], p: list[int]) -> list[int]:
    n = len(ordered)
    best = [0.0] * (n + 1)
    take_flag = [False] * n
    for j in range(1, n + 1):
        c = ordered[j - 1]
        take = c.value + best[p[j - 1] + 1]
        skip = best[j - 1]
        if take > skip:
            best[j] = take
            take_flag[j - 1] = True
        else:
            best[j] = skip
    idx: list[int] = []
    j = n
    while j > 0:
        if take_flag[j - 1]:
            idx.append(j - 1)
            j = p[j - 1] + 1
        else:
            j -= 1
    idx.reverse()
    return idx


def _dp_with_fairness(ordered: list[Contact], p: list[int], cap: int) -> list[int]:
    n = len(ordered)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), n * 4 + 1000))
    sat_ids = sorted({c.norad_id for c in ordered})
    sat_index = {sid: i for i, sid in enumerate(sat_ids)}
    full_budget = tuple([cap] * len(sat_ids))
    memo: dict[tuple[int, tuple[int, ...]], float] = {}

    def value(j: int, budget: tuple[int, ...]) -> float:
        if j == 0:
            return 0.0
        key = (j, budget)
        if key in memo:
            return memo[key]
        c = ordered[j - 1]
        skip = value(j - 1, budget)
        sidx = sat_index[c.norad_id]
        take = float("-inf")
        if budget[sidx] > 0:
            new_budget = budget[:sidx] + (budget[sidx] - 1,) + budget[sidx + 1:]
            take = c.value + value(p[j - 1] + 1, new_budget)
        res = max(skip, take)
        memo[key] = res
        return res

    value(n, full_budget)
    idx: list[int] = []
    j, budget = n, full_budget
    while j > 0:
        c = ordered[j - 1]
        skip = value(j - 1, budget)
        sidx = sat_index[c.norad_id]
        take = float("-inf")
        new_budget = budget
        if budget[sidx] > 0:
            new_budget = budget[:sidx] + (budget[sidx] - 1,) + budget[sidx + 1:]
            take = c.value + value(p[j - 1] + 1, new_budget)
        if take > skip:
            idx.append(j - 1)
            budget = new_budget
            j = p[j - 1] + 1
        else:
            j -= 1
    idx.reverse()
    return idx


def weighted_dp(
    contacts: Sequence[Contact],
    antenna: AntennaConfig,
    horizon_seconds: float = 86400.0,
    fairness: FairnessConfig = FairnessConfig(),
) -> ScheduleResult:
    """Weighted Interval Scheduling DP using conservative worst-case slew bounds."""
    t_start = time.perf_counter()
    if not contacts:
        return _make_result("weighted_dp", [], horizon_seconds, 0.0, proved_optimal=False)

    ordered = sorted(contacts, key=lambda c: c.los_epoch_s)
    min_gap_s = conservative_worst_case_slew_s(antenna)
    p = _last_compatible_indices(ordered, min_gap_s)

    cap = fairness.max_contacts_per_satellite_per_day
    if cap is None:
        idx = _dp_unconstrained(ordered, p)
    else:
        idx = _dp_with_fairness(ordered, p, cap)

    scheduled = sorted((ordered[i] for i in idx), key=lambda c: c.aos_epoch_s)
    return _make_result("weighted_dp", scheduled, horizon_seconds, time.perf_counter() - t_start)


def exact_cpsat(
    contacts: Sequence[Contact],
    antenna: AntennaConfig,
    horizon_seconds: float = 86400.0,
    fairness: FairnessConfig = FairnessConfig(),
    cpsat: CpSatConfig = CpSatConfig(),
) -> ScheduleResult:
    """Exact scheduling via OR-Tools CP-SAT Selective-TSP circuit formulation (from GSPS)."""
    t_start = time.perf_counter()
    ordered = sorted(contacts, key=lambda c: c.aos_epoch_s)
    n = len(ordered)
    if n == 0:
        return _make_result("exact_cpsat", [], horizon_seconds, time.perf_counter() - t_start, proved_optimal=True)

    t0 = ordered[0].aos_epoch_s
    aos_s = [int(round(c.aos_epoch_s - t0)) for c in ordered]
    los_s = [int(round(c.los_epoch_s - t0)) for c in ordered]

    model = cp_model.CpModel()
    included = [model.new_bool_var(f"included_{i}") for i in range(n)]
    intervals = [
        model.new_optional_interval_var(
            aos_s[i], max(1, los_s[i] - aos_s[i]), max(aos_s[i] + 1, los_s[i]), included[i], f"iv_{i}"
        )
        for i in range(n)
    ]
    model.add_no_overlap(intervals)

    depot = n
    arcs: list[tuple[int, int, cp_model.IntVar]] = []
    self_loop_vars: dict[int, cp_model.IntVar] = {}
    depot_out_vars: dict[int, cp_model.IntVar] = {}
    depot_in_vars: dict[int, cp_model.IntVar] = {}
    arc_vars: dict[tuple[int, int], cp_model.IntVar] = {}

    for i in range(n):
        self_loop = model.new_bool_var(f"skip_{i}")
        arcs.append((i, i, self_loop))
        model.add(included[i] + self_loop == 1)
        self_loop_vars[i] = self_loop

    depot_self = model.new_bool_var("depot_self")
    arcs.append((depot, depot, depot_self))

    for i in range(n):
        d_out = model.new_bool_var(f"depot_to_{i}")
        d_in = model.new_bool_var(f"{i}_to_depot")
        arcs.append((depot, i, d_out))
        arcs.append((i, depot, d_in))
        depot_out_vars[i] = d_out
        depot_in_vars[i] = d_in

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            req_s = required_slew_s(ordered[i], ordered[j], antenna)
            if los_s[i] + math.ceil(req_s) <= aos_s[j]:
                lit = model.new_bool_var(f"arc_{i}_{j}")
                arcs.append((i, j, lit))
                arc_vars[(i, j)] = lit

    model.add_circuit(arcs)

    # Warm-start from weighted_dp feasible schedule
    id_to_idx = {id(c): i for i, c in enumerate(ordered)}
    warm = weighted_dp(ordered, antenna, horizon_seconds, fairness)
    warm_seq = [id_to_idx[id(c)] for c in sorted(warm.scheduled_contacts, key=lambda x: x.aos_epoch_s) if id(c) in id_to_idx]
    warm_set = set(warm_seq)
    if warm_seq:
        for i in range(n):
            model.add_hint(included[i], 1 if i in warm_set else 0)
            model.add_hint(self_loop_vars[i], 0 if i in warm_set else 1)
            model.add_hint(depot_out_vars[i], 1 if i == warm_seq[0] else 0)
            model.add_hint(depot_in_vars[i], 1 if i == warm_seq[-1] else 0)
        model.add_hint(depot_self, 0)
        used_arcs = set(zip(warm_seq[:-1], warm_seq[1:]))
        for (i, j), lit in arc_vars.items():
            if (i, j) in used_arcs:
                model.add_hint(lit, 1)

    cap = fairness.max_contacts_per_satellite_per_day
    if cap is not None:
        by_sat: dict[int, list[int]] = defaultdict(list)
        for i, c in enumerate(ordered):
            by_sat[c.norad_id].append(i)
        for idxs in by_sat.values():
            model.add(sum(included[i] for i in idxs) <= cap)

    model.maximize(sum(int(round(ordered[i].value * VALUE_SCALE)) * included[i] for i in range(n)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cpsat.time_limit_s
    solver.parameters.num_search_workers = cpsat.num_search_workers
    status = solver.solve(model)
    wall = time.perf_counter() - t_start

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return _make_result("exact_cpsat", [], horizon_seconds, wall, proved_optimal=False)

    chosen = sorted((ordered[i] for i in range(n) if solver.value(included[i])), key=lambda c: c.aos_epoch_s)
    return _make_result(
        "exact_cpsat",
        chosen,
        horizon_seconds,
        wall,
        proved_optimal=(status == cp_model.OPTIMAL),
    )


def exact_branch_and_bound(
    contacts: Sequence[Contact],
    antenna: AntennaConfig,
    horizon_seconds: float = 86400.0,
    time_limit_s: float = 5.0,
) -> ScheduleResult:
    """Exact Branch-and-Bound fallback solver."""
    t_start = time.perf_counter()
    n = len(contacts)
    if n == 0:
        return _make_result("exact_branch_and_bound", [], horizon_seconds, 0.0, proved_optimal=True)

    ordered = sorted(contacts, key=lambda c: c.aos_epoch_s)
    suffix_sum = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_sum[i] = suffix_sum[i + 1] + ordered[i].value

    greedy_sol = greedy_eft(ordered, antenna, horizon_seconds)
    best_schedule = list(greedy_sol.scheduled_contacts)
    best_value = greedy_sol.total_value
    timed_out = False

    def dfs(idx: int, current_sched: list[Contact], current_val: float) -> None:
        nonlocal best_schedule, best_value, timed_out
        if time.perf_counter() - t_start > time_limit_s:
            timed_out = True
            return
        if current_val + suffix_sum[idx] <= best_value:
            return
        if idx >= n:
            if current_val > best_value:
                best_value = current_val
                best_schedule = list(current_sched)
            return
        cand = ordered[idx]
        if not current_sched or is_slew_feasible(current_sched[-1], cand, antenna):
            current_sched.append(cand)
            dfs(idx + 1, current_sched, current_val + cand.value)
            current_sched.pop()
        dfs(idx + 1, current_sched, current_val)

    dfs(0, [], 0.0)
    return _make_result(
        "exact_branch_and_bound",
        best_schedule,
        horizon_seconds,
        time.perf_counter() - t_start,
        proved_optimal=not timed_out,
    )


def solve_schedule(
    passes: Sequence[PassEvent],
    antenna: AntennaConfig = AntennaConfig(),
    value_config: ValueModelConfig = ValueModelConfig(),
    algorithm: str = "exact_cpsat",
    fairness: FairnessConfig = FairnessConfig(),
    horizon_seconds: float = 86400.0,
) -> ScheduleResult:
    """Unified entrypoint for pass contact scheduling."""
    contacts = convert_passes_to_contacts(passes, antenna, value_config)
    if algorithm in ("exact", "exact_cpsat"):
        return exact_cpsat(contacts, antenna, horizon_seconds, fairness)
    if algorithm == "exact_branch_and_bound":
        return exact_branch_and_bound(contacts, antenna, horizon_seconds)
    if algorithm == "weighted_dp":
        return weighted_dp(contacts, antenna, horizon_seconds, fairness)
    if algorithm == "greedy_value_density":
        return greedy_value_density(contacts, antenna, horizon_seconds, fairness)
    return greedy_eft(contacts, antenna, horizon_seconds, fairness)


def compare_algorithms(
    passes: Sequence[PassEvent],
    antenna: AntennaConfig = AntennaConfig(),
    value_config: ValueModelConfig = ValueModelConfig(),
    fairness: FairnessConfig = FairnessConfig(),
    horizon_seconds: float = 86400.0,
) -> list[ScheduleResult]:
    """Runs all 4 GSPS algorithms and computes optimality gap relative to exact_cpsat."""
    contacts = convert_passes_to_contacts(passes, antenna, value_config)
    exact_res = exact_cpsat(contacts, antenna, horizon_seconds, fairness)
    results = [
        greedy_eft(contacts, antenna, horizon_seconds, fairness),
        greedy_value_density(contacts, antenna, horizon_seconds, fairness),
        weighted_dp(contacts, antenna, horizon_seconds, fairness),
        exact_res,
    ]
    opt_val = exact_res.total_value
    for r in results:
        if opt_val > 0:
            r.optimality_gap_pct = round(max(0.0, (opt_val - r.total_value) / opt_val * 100.0), 3)
    return results
