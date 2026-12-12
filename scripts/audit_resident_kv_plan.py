#!/usr/bin/env python3
"""Audit the SSA edges exported by native_checkpoint_probe, not runtime admission."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def audit(plan):
    if plan["scope"] != "actual_compiled_native_graph_before_forward":
        raise ValueError("Expected an actual compiled Native graph from native_checkpoint_probe")
    pairs = []
    for body in plan["plugin_partitions"]:
        producers = {}
        uses = collections.defaultdict(list)
        for node in body["nodes"]:
            for port, value in enumerate(node["inputs"]):
                if value is not None:
                    uses[value].append((node["id"], port))
            for value in node["outputs"]:
                if value is not None:
                    if value in producers:
                        raise ValueError(f"Partition {body['node']} has two producers of %{value}")
                    producers[value] = node

        def producer(value, op):
            node = producers.get(value)
            if node and node["domain"] in ("", "ai.onnx") and node["op"] == op:
                return node
            return None

        for attention in body["nodes"]:
            if producer(next(iter(attention["outputs"]), None), "Attention") is not attention:
                continue
            if len(attention["inputs"]) != 4 or len(attention["outputs"]) != 1:
                continue
            writers = []
            for port in (1, 2):
                cast = producer(attention["inputs"][port], "Cast")
                scatter = cast and producer(cast["inputs"][0], "ScatterElements")
                if not scatter:
                    break
                history, indices, update = scatter["inputs"]
                present, = scatter["outputs"]
                expand = producer(indices, "Expand")
                view = expand and producer(expand["inputs"][0], "Unsqueeze")
                shape = expand and producer(expand["inputs"][1], "Shape")
                update_cast = producer(update, "Cast")
                writers.append({
                    "scatter": scatter["id"],
                    "history": history,
                    "present": present,
                    "update": update,
                    "update_cast_source": update_cast["inputs"][0] if update_cast else None,
                    "indices": indices,
                    "shape_operand": shape["inputs"][0] if shape else None,
                    "position": view["inputs"][0] if view else None,
                    "position_view": view["outputs"][0] if view else None,
                    "history_boundary_input": history in body["inputs"],
                    "present_boundary_output": present in body["outputs"],
                    "exclusive_body_uses": (
                        uses[history] == [(scatter["id"], 0)]
                        and uses[present] == [(cast["id"], 0)]
                        and uses[cast["outputs"][0]] == [(attention["id"], port)]
                    ),
                })
            if len(writers) != 2:
                continue
            visibility = attention["inputs"][3]
            unsqueeze = producer(visibility, "Unsqueeze")
            predicate = unsqueeze and producer(unsqueeze["inputs"][0], "Greater")
            # Greater produces Bool; Unsqueeze preserves its element type.
            key, value = writers
            shared = key["position_view"] is not None and all(
                key[field] == value[field] for field in ("position_view", "position")
            )
            pairs.append({
                "partition": body["node"],
                "attention": attention["id"],
                "writers": writers,
                "shared_position": shared,
                "visibility": visibility,
                "visibility_is_bool": bool(predicate),
                "refusals": [
                    f"ScatterElements {w['scatter']}: Expand uses Shape(%{w['shape_operand']})"
                    f" instead of Shape(exact update %{w['update']})"
                    for w in writers if w["shape_operand"] != w["update"]
                ],
            })
    if not pairs:
        raise ValueError("No paired Cast(ScatterElements) Attention inputs were found in the export")
    # The export shows body use lists, not all uses of fused boundary ports in
    # the outer graph. Even a matching body is not a decoder admission proof.
    return {
        "scope": "compiled_partition_ssa_only",
        "context_ceiling": plan["context_ceiling"],
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="native_checkpoint_probe .plan.json")
    args = parser.parse_args()
    try:
        data = args.plan.read_bytes()
        report = audit(json.loads(data))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Cannot audit {args.plan}: {error}; supply a complete probe plan.\n")
    print(json.dumps({"plan_sha256": hashlib.sha256(data).hexdigest(), **report}, indent=2))


if __name__ == "__main__":
    main()
