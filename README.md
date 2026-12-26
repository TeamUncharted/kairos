<div align="center">
  <img src="assets/kairos_logo.png" alt="KAIROS logo" width="180">
  <h1>KAIROS: Adaptive Traffic Signals Without Digging the Road</h1>
  <p><strong>The right moment to turn green.</strong></p>
  <p>Team UNCHARTED · Vellore Institute of Technology, Chennai · 2027 WFEO Hackathon, Challenge 3</p>
</div>

![KAIROS processing pipeline](assets/pipeline_strip.png)

KAIROS is a research prototype for adaptive traffic-signal coordination using existing roadside CCTV. It combines a graph-attention policy, recurrent state, a traffic-theory prior and a deterministic safety shield. The aim is to improve coordination without installing inductive loops in the road.

The simulator and evaluation code use SUMO. The edge runtime is a separate advisory prototype. It always returns `actuate_relays=False` and does not operate physical traffic signals.

## Contents

- A custom SUMO environment with graph-based junction observations.
- A GATv2 and GRU actor-critic policy with a traffic-theory prior.
- Fixed-time, actuated and MaxPressure baseline controllers.
- A deterministic safety shield for clearance, spillback, wrong-side conflicts and emergency preemption.
- An edge runtime with latency and sensor watchdogs, fallback modes and versioned audit records.
- A single-camera CCTV adapter that converts manually defined approach regions into the same 82-value node feature format used by the policy.
- Trained checkpoints, network and route files, validation history, evaluation results and figures.

## Model and runtime

The included `models/policy_s42.pt` checkpoint contains 67,075 trainable parameters. The raw FP32 parameter values occupy about 262 KiB. The checkpoint file is 832.9 KiB because it also stores training state and metadata. The validation-best checkpoint is `models/policy_s42_best.pt`.

The node feature vector has 82 values: 10 junction-level features and 12 phase slots with 6 features each. The edge feature vector has 3 values.

The CCTV adapter processes frames in memory. It does not write video by default. An annotated debug clip is written only when you pass `--save-debug-video`. Its motion estimate uses frame-to-frame proximity and does not track vehicle identities or provide calibrated speed measurements. Emergency vehicle detection is not implemented in the current camera adapter; emergency requests are handled through a separate advisory input.

## Results

Five seeds (42 to 46), 1,200 simulated seconds per run, on four city networks that were not used in training. The raw records are in `final_eval/s5/`.

Mean time loss per vehicle in seconds (lower is better, best in bold):

| City | Fixed-time | Actuated | MaxPressure | Prior only | KAIROS |
|---|---:|---:|---:|---:|---:|
| Delhi CP | 387.6 | 491.3 | 516.4 | 442.4 | **339.7** |
| Hyderabad Abids | 422.0 | 361.9 | 367.1 | **318.8** | 325.2 |
| Chennai OMR | 631.3 | 602.9 | 614.5 | **554.3** | 559.6 |
| Bengaluru MG Road | 500.9 | 407.8 | 518.4 | **384.3** | 419.0 |

"Prior only" is the traffic-theory prior and safety shield with no learned correction.

KAIROS has lower delay than fixed-time control in all four cities. It is the best controller only in Delhi CP. In Hyderabad, Chennai and Bengaluru the prior-only controller has lower delay, and in Bengaluru the actuated controller does too. The learned correction is therefore not yet a consistent improvement over the prior.

| City | KAIROS delay vs fixed | Completed trips vs fixed | Ambulance time, fixed (s) | Ambulance time, prior only (s) | Ambulance time, KAIROS (s) | p-value, delay vs fixed |
|---|---:|---:|---:|---:|---:|---:|
| Delhi CP | -12.3% | +11.1% | 183.2 | 148.2 | 151.5 | 0.0365 |
| Hyderabad Abids | -22.9% | +18.6% | 241.5 | 101.7 | 99.9 | 0.0002 |
| Chennai OMR | -11.3% | +24.9% | 533.2 | 105.5 | 101.3 | 0.0016 |
| Bengaluru MG Road | -16.4% | +14.1% | 572.6 | 584.9 | 485.0 | 0.0049 |

In three cities prior only and KAIROS have similar ambulance times, so most of that gain does not come from the learned part. Bengaluru is the exception (584.9 s against 485.0 s). P-values come from a two-sided paired t-test over five seeds; with a sample this small, read them as indicative. Ambulance times include trips still unfinished at the 1,200-second limit.

![Delay comparison](paper_figures/fig3_consistency_dotplot.png)

![Ambulance transit comparison](paper_figures/fig4_ambulance_dumbbell.png)

### Road blockage with a wrong-side flag

The evaluator blocks a road and, for two 25-second windows, tells the shield that a chosen lane has wrong-side traffic. No wrong-way vehicle is simulated, so this tests how the signals respond to a flag, not whether the system can detect the event. Exposure is the number of junction-seconds with a green on the flagged lane.

| City | Shield | Exposure (junction-s) | Time loss (s) | Ambulance time (s) |
|---|---|---:|---:|---:|
| Bengaluru MG Road | on | 0.0 | 462.9 | 494.0 |
| Bengaluru MG Road | off | 24.2 | 502.0 | 634.7 |
| Delhi CP | on | 48.8 | 347.7 | 151.5 |
| Delhi CP | off | 58.8 | 337.8 | 158.9 |

The shield removes the exposure in Bengaluru but only part of it in Delhi. There, at some junctions every green phase serves the flagged lane, and the shield has no all-red state to fall back on. In Delhi, time loss is also slightly higher with the shield on.

### Sensor noise (Delhi CP)

| Noise on the policy input | Prior only (s) | KAIROS (s) |
|---|---:|---:|
| None | 442.4 | 339.7 |
| 15% noise, 10% dropout | 451.4 | 322.5 |
| 30% noise, 20% dropout | 430.3 | 329.8 |

The noise applies only to the input of these two controllers. The safety shield and the other baselines still read exact simulator values, so these runs do not represent a full camera pipeline.

These are simulation results, not a field safety certification.

## Repository layout

```text
kairos/
├── .gitattributes
├── .gitignore
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── graph_builder.py
│   │   ├── sumo_env.py
│   │   └── safety_shield.py
│   ├── model/
│   │   └── unified_policy.py
│   ├── baselines/
│   │   └── controllers.py
│   ├── edge/
│   │   ├── runtime.py
│   │   └── cctv_adapter.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   ├── test_graph_builder.py
│   └── test_edge_runtime.py
├── models/
├── net/
├── demand/
├── final_eval/
├── paper_figures/
├── scripts/
│   └── make_figures.py
├── assets/
└── docs/
    ├── OSM_DATA_NOTICE.md
    ├── RESULTS_PROVENANCE.md
    └── benchmark_summary.json
```

## Setup

Use Python 3.10 or newer. On Windows, the tests and a sample evaluation were also run on Python 3.14.6. Create and activate a virtual environment, then install the Python packages:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the SUMO application separately from the [official downloads page](https://sumo.dlr.de/docs/Downloads.php). Add the SUMO `bin` directory to `PATH` and set `SUMO_HOME` to the SUMO installation directory. The Python packages `sumolib` and `traci` are listed in `requirements.txt`; they do not install the SUMO application itself.

## Quick checks

These checks do not start a SUMO simulation, but they require the Python dependencies and the included model checkpoint:

```bash
python -m compileall -q src tests
python -m pytest -q
```

## Run an evaluation

After installing SUMO and setting `SUMO_HOME`, run a five-seed benchmark:

```bash
python -m src.evaluate --net net/hyderabad_abids.net.xml --route demand/hyderabad_abids.rou.xml --duration 1200 --seeds 5 --modes fixed actuated maxpressure prior_only kairos --residual-alpha 0.5 --model models/policy_s42.pt --out-json final_eval/new_runs/hyderabad_abids_s5.json
```

Results are written to the path given in `--out-json`.

The result figures can be rebuilt from `final_eval/s5/`:

```bash
python scripts/make_figures.py
```

## Run training

```bash
python -m src.train --episodes 600 --steps 1200 --workers 4 --seed 42 --val-every 20 --save models/policy_new.pt
```

Training and evaluation require a working SUMO installation. The repository includes a trained checkpoint (`policy_s42.pt`), so you can run the evaluation and the edge runtime without training.

## Run the CCTV advisory prototype

Use a video file:

```bash
python -m src.edge.cctv_adapter --video path/to/traffic_clip.mp4 --model models/policy_s42.pt --no-yolo
```

Or use the default camera:

```bash
python -m src.edge.cctv_adapter --camera --model models/policy_s42.pt --no-yolo
```

The camera regions are presets and need calibration for a real camera view. The current adapter is a prototype, not a field-calibrated perception system. No relay actuation is implemented.

## Licence and data

The KAIROS source code and project materials were written by Satyam Sharma, Copyright (C) 2026, and are released under the [GNU AGPL version 3](LICENSE).

The optional CCTV adapter uses Ultralytics YOLO, which is offered under AGPL-3.0 or an Enterprise licence. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Network and route data derived from OpenStreetMap is © OpenStreetMap contributors, under the [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [`docs/OSM_DATA_NOTICE.md`](docs/OSM_DATA_NOTICE.md).

## Scope and limitations

- Advisory only: the edge runtime sets `actuate_relays=False` unconditionally. Physical cabinet actuation is not implemented.
- Perception: the CCTV adapter estimates approach-level counts and rough motion from one camera. It does not track vehicle identities, provide calibrated speed measurements or detect emergency vehicles. Its region presets require calibration.
- Safety: the safety shield is tested in simulation and has no all-red fallback. This project is not certified for deployment on live traffic infrastructure.
- Dependencies: `requirements.txt` uses minimum versions. For a repeatable experiment, record the exact Python and package versions from the machine that runs it.

## Team UNCHARTED

- Satyam Sharma, CSE Data Science
- Jignesh Mishra, CSE AI & Robotics
- Tanmay Soni, CSE AIML
- Naman, CSE Data Science
