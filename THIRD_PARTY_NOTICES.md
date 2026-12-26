# Third-party notices

KAIROS depends on third-party software and data, each under its own licence.

## Ultralytics YOLO

`src/edge/cctv_adapter.py` can use YOLO from the `ultralytics` package; pass `--no-yolo` to turn it off. No Ultralytics source code or weights are included here. Ultralytics offers AGPL-3.0 or an Enterprise licence, and KAIROS uses the AGPL-3.0 route. See [Ultralytics licensing](https://www.ultralytics.com/license).

## OpenStreetMap

See [`docs/OSM_DATA_NOTICE.md`](docs/OSM_DATA_NOTICE.md).

## Python packages and SUMO

The packages in `requirements.txt` (NumPy, PyTorch, PyTorch Geometric, Gymnasium, OpenCV, Ultralytics, sumolib, traci, pytest and Matplotlib) are installed separately and keep their own licences. [SUMO](https://sumo.dlr.de/docs/Downloads.php) is also installed separately.
