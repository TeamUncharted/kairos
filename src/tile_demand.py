import argparse
import xml.etree.ElementTree as ET


def tile_route_file(in_path: str, out_path: str, repeats: int = 12, shift_s: float = 300.0):
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if shift_s <= 0.0:
        raise ValueError(f"shift_s must be > 0, got {shift_s}")

    tree = ET.parse(in_path)
    root = tree.getroot()

    base_elems = []
    header_elems = []
    for elem in list(root):
        if elem.tag in ("vehicle", "trip", "flow"):
            base_elems.append(elem)
        else:
            header_elems.append(elem)

    new_root = ET.Element(root.tag, root.attrib)
    for h in header_elems:
        new_root.append(h)

    timed_items = []
    for k in range(repeats):
        offset = k * shift_s
        for idx, elem in enumerate(base_elems):
            cloned = ET.fromstring(ET.tostring(elem))
            orig_id = cloned.get("id", f"item_{idx}")
            cloned.set("id", f"t{k}_{orig_id}")
            if "depart" in cloned.attrib:
                t_val = float(cloned.get("depart")) + offset
                cloned.set("depart", f"{t_val:.2f}")
                sort_t = t_val
            elif "begin" in cloned.attrib:
                b_val = float(cloned.get("begin")) + offset
                cloned.set("begin", f"{b_val:.2f}")
                if "end" in cloned.attrib:
                    e_val = float(cloned.get("end")) + offset
                    cloned.set("end", f"{e_val:.2f}")
                sort_t = b_val
            else:
                sort_t = offset
            timed_items.append((sort_t, k, idx, cloned))

    timed_items.sort(key=lambda x: (x[0], x[1], x[2]))
    for _, _, _, cloned in timed_items:
        new_root.append(cloned)

    if hasattr(ET, "indent"):
        ET.indent(new_root, space="    ")
    ET.ElementTree(new_root).write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {len(timed_items)} tiled demand items ({repeats}x every {shift_s:.0f}s) -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in-route", required=True)
    p.add_argument("--out-route", required=True)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--shift", type=float, default=300.0)
    args = p.parse_args()
    tile_route_file(args.in_route, args.out_route, repeats=args.repeats, shift_s=args.shift)