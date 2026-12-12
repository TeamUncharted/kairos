import xml.etree.ElementTree as ET
import numpy as np
from collections import deque

MAX_GREEN_PHASES = 12


class NetworkGraphBuilder:
    """
    Parses any SUMO .net.xml file to extract:
    1. Directed Traffic Signal Graph (edge_index, edge_attr)
    2. Legal Green Phases & Mandatory Yellow Transitions per junction
    3. Action Mask (N_signals, MAX_GREEN_PHASES)
    """
    def __init__(self, net_file: str):
        self.net_file = net_file
        self.tree = ET.parse(net_file)
        self.root = self.tree.getroot()

        self.tls_ids = []
        self.tl_to_idx = {}
        self.green_phases = {}
        self.yellow_map = {}
        self.action_mask = None

        self.edge_index = None
        self.edge_attr = None

        self._parse_tl_logics()
        self._build_signal_graph()

    def _parse_tl_logics(self):
        raw_tls = self.root.findall("tlLogic")
        by_id = {}
        for tl in raw_tls:
            tid = tl.get("id")
            if not tid:
                continue
            if tid not in by_id or tl.get("programID") == "0":
                by_id[tid] = tl

        tl_elements = [by_id[tid] for tid in sorted(by_id.keys())]

        self.tls_ids = [tl.get("id") for tl in tl_elements]
        self.tl_to_idx = {tl_id: idx for idx, tl_id in enumerate(self.tls_ids)}

        num_tls = len(self.tls_ids)
        self.action_mask = np.zeros((num_tls, MAX_GREEN_PHASES), dtype=bool)

        for idx, tl_el in enumerate(tl_elements):
            tl_id = tl_el.get("id")
            phases = tl_el.findall("phase")

            g_indices = []
            for p_idx, p in enumerate(phases):
                state = p.get("state", "")
                if ('G' in state or 'g' in state) and ('y' not in state.lower()):
                    g_indices.append(p_idx)

            if not g_indices and len(phases) > 0:
                g_indices = [0]

            g_indices = g_indices[:MAX_GREEN_PHASES]
            self.green_phases[tl_id] = g_indices
            self.action_mask[idx, :len(g_indices)] = True

            y_map = {}
            num_p = len(phases)
            for g_idx in g_indices:
                next_idx = (g_idx + 1) % num_p
                next_state = phases[next_idx].get("state", "").lower()
                if 'y' in next_state:
                    y_map[g_idx] = next_idx
                else:
                    y_map[g_idx] = None
            self.yellow_map[tl_id] = y_map

    def _build_signal_graph(self):
        edge_info = {}
        adj_edges = {}

        for edge in self.root.findall("edge"):
            if edge.get("function") == "internal":
                continue
            eid = edge.get("id")
            from_n = edge.get("from")
            to_n = edge.get("to")
            lanes = edge.findall("lane")
            length = float(lanes[0].get("length", 100.0)) if lanes else 100.0
            num_lanes = len(lanes)

            edge_info[eid] = (from_n, to_n, length, num_lanes)
            adj_edges.setdefault(from_n, []).append(eid)

        tl_nodes = {t: set() for t in self.tls_ids}
        for conn in self.root.findall("connection"):
            t = conn.get("tl")
            fe = conn.get("from")
            if t in tl_nodes and fe in edge_info:
                tl_nodes[t].add(edge_info[fe][1])
        node_to_tl = {}
        for t in self.tls_ids:
            if not tl_nodes[t]:
                tl_nodes[t].add(t)
            for n in tl_nodes[t]:
                node_to_tl[n] = t

        src_list, dst_list, attr_list = [], [], []

        for i in range(len(self.tls_ids)):
            src_list.append(i)
            dst_list.append(i)
            attr_list.append([0.0, 1.0, 0.0])

        for u_id in self.tls_ids:
            u_idx = self.tl_to_idx[u_id]
            visited_edges = set()
            queue = deque()

            for start_node in tl_nodes[u_id]:
                for start_e in adj_edges.get(start_node, []):
                    _, to_n, length, lanes = edge_info[start_e]
                    queue.append((to_n, length, lanes))
                    visited_edges.add(start_e)

            connected_targets = {}

            while queue:
                curr_node, dist, lanes = queue.popleft()
                if dist > 800.0:
                    continue

                if curr_node in node_to_tl and node_to_tl[curr_node] != u_id:
                    v_idx = self.tl_to_idx[node_to_tl[curr_node]]
                    if v_idx not in connected_targets or dist < connected_targets[v_idx][0]:
                        connected_targets[v_idx] = (dist, lanes)
                    continue

                for next_e in adj_edges.get(curr_node, []):
                    if next_e not in visited_edges:
                        visited_edges.add(next_e)
                        _, next_to, next_len, next_lanes = edge_info[next_e]
                        queue.append((next_to, dist + next_len, min(lanes, next_lanes)))

            for v_idx, (dist, lanes) in connected_targets.items():
                d_n, l_n = min(dist / 500.0, 2.0), min(lanes / 4.0, 1.0)
                src_list.append(u_idx)
                dst_list.append(v_idx)
                attr_list.append([d_n, l_n, 1.0])
                src_list.append(v_idx)
                dst_list.append(u_idx)
                attr_list.append([d_n, l_n, -1.0])

        self.edge_index = np.array([src_list, dst_list], dtype=np.int64)
        self.edge_attr = np.array(attr_list, dtype=np.float32).reshape(-1, 3)


if __name__ == "__main__":
    for test_map in ["net/grid.net.xml", "net/delhi_cp.net.xml", "net/chennai_omr.net.xml"]:
        gb = NetworkGraphBuilder(test_map)
        print(
            f"{test_map:25s} | Nodes: {len(gb.tls_ids):3d} | "
            f"Directed Edges: {gb.edge_index.shape[1]:3d} | Valid Mask Sum: {gb.action_mask.sum()}"
        )