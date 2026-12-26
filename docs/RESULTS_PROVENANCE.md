# Where the results come from

## Evaluation records

`final_eval/s5/` holds the JSON output of the runs behind the README tables, five seeds (42 to 46) per setting, made with the current code and `models/policy_s42.pt` on CPU (Linux, Python 3.12). Each file uses the same fields that `python -m src.evaluate --out-json` writes. Numbers can differ with other SUMO or PyTorch versions.

`docs/benchmark_summary.json` is a short summary of the four clean city runs.

## Training

`models/policy_s42_config.json` lists the training scenarios: eleven `train_XX` grids, three OpenStreetMap-based networks and two demand profiles on `net/grid.net.xml`. `train_09` and `train_osm_pune_camp` are held out for validation. The four evaluation cities are not used in training.

The checkpoint was trained before these evaluation runs and was not tuned on them.

## Figures

- Figures 3 to 6 are built by `scripts/make_figures.py` from `final_eval/s5/`.
- Figure 8 is a proposed rollout plan. No field deployment has taken place.
