import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from src.env.graph_builder import MAX_GREEN_PHASES, NetworkGraphBuilder

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = sorted((ROOT / "net").glob("*.net.xml"))
ROUTES = sorted((ROOT / "demand").glob("*.rou.xml"))


@pytest.mark.parametrize("network_path", NETWORKS, ids=lambda path: path.name)
def test_network_builds_a_valid_junction_graph(network_path):
    graph = NetworkGraphBuilder(str(network_path))

    assert graph.tls_ids
    assert graph.edge_index.ndim == 2
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape == (graph.edge_index.shape[1], 3)
    assert graph.action_mask.shape == (len(graph.tls_ids), MAX_GREEN_PHASES)


def test_route_files_are_parseable_and_have_networks():
    for route_path in ROUTES:
        ET.parse(route_path)
        route_name = route_path.name.removesuffix(".rou.xml")
        if route_name not in {"flows", "peak"}:
            network_path = ROOT / "net" / f"{route_name}.net.xml"
            assert network_path.is_file(), route_path.name
