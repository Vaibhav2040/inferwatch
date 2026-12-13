"""Fix sublinear TF in skl2onnx's TF-IDF export.

scikit-learn's sublinear_tf uses tf -> 1 + log(tf) on non-zero counts, but
skl2onnx (checked with 1.21.0) emits log(1 + tf). The two agree for tf=1 and
differ whenever a token repeats, which shifted probabilities by up to 0.05 on
the MindBridge test set. This rewrites that subgraph to the correct formula:

    where(tf > 0, 1 + log(max(tf, eps)), 0)
"""
from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper


def fix_sublinear_tf(model: onnx.ModelProto) -> int:
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    producers = {o: n for n in g.node for o in n.output}
    fixed = 0
    for log_node in [n for n in g.node if n.op_type == "Log"]:
        add = producers.get(log_node.input[0])
        if add is None or add.op_type != "Add":
            continue
        data, ones = (add.input[0], add.input[1]) if add.input[1] in inits else (add.input[1], add.input[0])
        if ones not in inits or not np.all(numpy_helper.to_array(inits[ones]) == 1):
            continue
        dtype = numpy_helper.to_array(inits[ones]).dtype
        p = f"sublinear_fix_{fixed}"
        g.initializer.extend(
            [
                numpy_helper.from_array(np.array(1e-12, dtype=dtype), f"{p}_eps"),
                numpy_helper.from_array(np.array(0, dtype=dtype), f"{p}_zero"),
            ]
        )
        out = log_node.output[0]
        new_nodes = [
            helper.make_node("Max", [data, f"{p}_eps"], [f"{p}_clip"]),
            helper.make_node("Log", [f"{p}_clip"], [f"{p}_log"]),
            helper.make_node("Add", [f"{p}_log", ones], [f"{p}_plus1"]),
            helper.make_node("Greater", [data, f"{p}_zero"], [f"{p}_mask"]),
            helper.make_node("Where", [f"{p}_mask", f"{p}_plus1", f"{p}_zero"], [out]),
        ]
        idx = list(g.node).index(log_node)
        g.node.remove(log_node)
        g.node.remove(add)
        for k, n in enumerate(new_nodes):
            g.node.insert(idx - 1 + k, n)
        fixed += 1
    onnx.checker.check_model(model)
    return fixed
