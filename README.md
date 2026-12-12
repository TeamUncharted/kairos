# KAIROS: Adaptive Traffic Signals Without Digging the Road

**The right moment to turn green.**

*Team UNCHARTED | Vellore Institute of Technology, Chennai, India | 2027 WFEO Hackathon (Challenge 3) | UN SDGs: 9, 11, 13, 3.6*

KAIROS is a lightweight adaptive traffic signal control prototype (**67,075 trainable parameters**, **~268 KB** raw FP32 weights, **832.9 KB** checkpoint, **3.56 ms** mean CPU policy inference for 57 junctions) designed to retrofit existing roadside CCTV poles without cutting asphalt for inductive loops. Raw video frames are processed locally inside the roadside cabinet and discarded in RAM by default; only an 82-dimensional numeric count schema reaches the controller.

> **Current Status:** Validated in a SUMO microscopic digital twin across 4 Indian cities and a working SUMO-free advisory shadow-mode software prototype (`actuate_relays=False` unconditionally). Field cabinet actuation is scoped for Phase 2.

---

## Key Simulation Results (5 Seeds, 1,200 s Peak Window)

All four cities were excluded from gradient training. Hyderabad Abids and Chennai OMR are strictly held-out test networks; Delhi CP and Bengaluru MG Rd were used to select the inference residual scale (`alpha = 0.5`) across opposite geometries.

| City | Fixed-Time Delay (s) | KAIROS Delay (s) | Delay Change | Completed Trips | Ambulance Transit (Fixed -> KAIROS)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Delhi CP** (Radial Ring) | 387.6 +/- 16.6 | **336.8 +/- 12.6** | **-13.1%** (`p=0.0175`) | +11.8% | 183.2 s -> **147.8 s** (-19.3%) |
| **Hyderabad Abids** (Held-Out) | 422.0 +/- 3.9 | **325.2 +/- 18.1** | **-22.9%** (`p=0.0002`) | +18.6% | 241.5 s -> **99.9 s** (-58.6%) |
| **Chennai OMR** (Held-Out) | 631.3 +/- 14.4 | **559.6 +/- 19.2** | **-11.3%** (`p=0.0016`) | +24.9% | 533.2 s -> **101.3 s** (-81.0%) |
| **Bengaluru MG Rd** (Linear) | 500.9 +/- 22.8 | **419.0 +/- 14.7** | **-16.4%** (`p=0.0049`) | +14.1% | 572.6 s -> **485.0 s** (-15.3%) |

*\*Ambulance averages include right-censored trips at the 1,200 s cap. Emergency gains come primarily from rule-based preemption paired with learned corridor coordination.*

- **Robustness:** Under 30% synthetic perception noise and 20% lane drops on Delhi CP, KAIROS (353.9 s) still beats sensor-free Fixed-Time (387.6 s) by 8.7%.
- **Safety Shield:** In Bengaluru compound chaos, enabling the deterministic Safety Shield cuts delay by 7.5%, ambulance transit by 22.2%, and wrong-side exposure to 0.0 junction-seconds (given the hazard flag).

---

## Repository Structure

    src/
      env/
        graph_builder.py        # OSM/SUMO road-graph extraction (MAX_GREEN_PHASES=12)
        sumo_env.py             # 82-dim feature builder, physics prior, R-PPO environment
        safety_shield.py        # Deterministic Safety Shield & emergency preemption
      model/
        unified_policy.py       # Phase-equivariant GATv2 + GRU actor-critic (67,075 params)
      baselines/
        controllers.py          # Fixed-Time, Actuated, and MaxPressure baselines
      edge/
        runtime.py              # SUMO-free advisory shadow-mode runtime & 3-tier Watchdog
        cctv_adapter.py         # Single-junction CCTV ROI vision prototype (82-dim schema)
      analysis/
        make_v2_figures.py      # 300-DPI figure generator (paper_figures_v2/)
        build_v2_submission.py  # Submission document builder
      train_v4.py               # Multi-topology R-PPO training loop
      evaluate_v4.py            # Multi-city, chaos, shield-ablation & noise benchmark
    tests/
      test_edge_runtime.py      # 22 automated Watchdog, JSON contract & CCTV schema tests
    models/                     # Trained checkpoint (kairos_v56_full_s42.pt) & CSV logs
    net/ & demand/              # OpenStreetMap Indian city networks & SUMO demand files
    final_eval/                 # Structured 5-seed JSON evaluation logs & audit trails
    paper_figures_v2/           # Generated 300-DPI figures (.png + .svg)

---

## Quick Verification (No SUMO Required)

    pip install -r requirements.txt
    python -m compileall -q src tests
    python -m pytest -q

Expected: `22 passed` (covers Watchdog config validation, strict Boolean `shadow_mode` and mask dtypes, GRU hidden-state reset on Tier 2/3 fallback, versioned JSONL audit logging, and 82-dim CCTV shape compatibility).

## Running SUMO Benchmarks & Figures

    python -m src.evaluate_v4 --net net/hyderabad_abids.net.xml --route demand/hyderabad_abids.rou.xml --duration 1200 --seeds 5 --modes fixed actuated maxpressure prior_only kairos_v4 --residual-alpha 0.5 --out-json final_eval/s5/hyderabad_abids_s5.json
    python -m src.analysis.make_v2_figures

---

## Scope & Limitations

- **Shadow Mode Only:** `src/edge/runtime.py` runs in advisory shadow mode (`actuate_relays=False`). Physical cabinet relay actuation, IRC:93 pedestrian intervals, and encrypted inter-cabinet links are Phase 2 milestones.
- **CCTV Calibration:** `src/edge/cctv_adapter.py` outputs the same 82-dim numeric schema; calibrating its bounding-box occupancy to simulator features is the first Phase 1 field task.
- **Environment:** Verified locally on Python 3.14; field-pilot packaging should pin Python 3.10 to 3.12 with locked dependencies.

## Team UNCHARTED

Satyam Sharma (CSE Data Science), Jignesh Mishra (CSE AI & Robotics), Tanmay Soni (CSE AIML), Naman (CSE Data Science)