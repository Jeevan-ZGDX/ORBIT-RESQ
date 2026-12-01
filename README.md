<<<<<<< HEAD
# SpaceOps Unified: Autonomous Spacecraft & Ground Station Mission Operations Platform

**SpaceOps Unified** fully integrates the engines, models, APIs, and interactive UI from all four aerospace projects into one cohesive platform:

1. **PassBeacon (`frontend/` + `astrodynamics/` + `api/`)**:
   - Interactive React 19 + Plotly 3D orthographic globe (`GlobeView`, `SidePanel`, `PassTable`, `SearchBar`)
   - Live WebSocket position streaming (`/ws/satellites`) & cached CelesTrak TLE client (`TLECacheClient`)
2. **Ground Station Pass Scheduler (`astrodynamics/` + `ground_station/`)**:
   - Vectorized `sgp4.api.Satrec` + Skyfield `wgs84` topocentric transforms + `scipy.optimize.brentq` AOS/LOS root-finding
   - **Google OR-Tools CP-SAT** Selective-TSP circuit solver (`exact_cpsat`) with `weighted_dp` warm-starting and daily per-satellite fairness caps, plus `weighted_dp`, `greedy_eft`, `greedy_value_density`, and `exact_branch_and_bound`
3. **Argus-RL (`spacecraft/`)**:
   - Full Gymnasium `EOSchedulingEnv` (15-dim observation space, `Discrete(2)` actions)
   - **Stable-Baselines3 PPO** neural policy (`PPOAutonomyPolicy`, pre-trained weights at `models/ppo_eo.zip`) connected to orbital power/thermal/SSMM bus physics and scheduled downlink passes
4. **Telemanom (`telemetry/`)**:
   - 2-layer stacked **PyTorch LSTM** (`TelemanomLSTM`, 80-80 units, dropout 0.3, multi-step diagonal prediction aggregation, early stopping)
   - Forward & inverse `ErrorWindow` **Non-Parametric Dynamic Thresholding (NDT)** with EWMA smoothing, `more_itertools` sequence grouping, and `p=0.13` pruning

---

## Quickstart

```bash
cd space-ops-unified
source .venv/bin/activate
export PYTHONPATH=src
```

### CLI Commands

```bash
# 1. Predict passes (Skyfield + SGP4 + Brentq)
python -m spaceops.cli predict --station hyderabad --hours 24

# 2. Compare GSPS antenna schedulers (OR-Tools CP-SAT vs DP vs Greedy)
python -m spaceops.cli schedule --station hyderabad --algo compare

# 3. Train / re-train Argus-RL PPO agent
python -m spaceops.cli train-ppo --timesteps 120000

# 4. Simulate spacecraft autonomy + scheduled downlinks
python -m spaceops.cli simulate --policy ppo --hours 24

# 5. Run complete end-to-end pipeline (SGP4 -> CP-SAT -> PPO -> LSTM+NDT)
python -m spaceops.cli run-all --policy ppo --output mission_report.json

# 6. Launch full-stack FastAPI + WebSocket + React 3D Globe Server
python -m spaceops.cli serve --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in a browser for the unified React UI (Orbit Globe, Contact Scheduler, Autonomy & Bus Simulator, and Telemetry NDT Audit).

---

## Automated Verification

```bash
PYTHONPATH=src pytest tests/
```
=======
# ORBIT-RESQ
>>>>>>> aef3f8514f718c287fc1e198d19ef7f3a176620f
