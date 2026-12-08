# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the AGD pool_3 network from the frozen graph, executing its ops with PyTorch."""

import operator

import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule


def legacy_resize(x, size):
    # TF1 ResizeBilinear uses asymmetric coordinates (no half-pixel offset).
    for dim, output in ((2, size[0]), (3, size[1])):
        length = x.shape[dim]
        coord = torch.arange(output, dtype=torch.float32, device=x.device) * (length / output)
        low = coord.long()
        high = (low + 1).clamp(max=length - 1)
        shape = [1] * 4
        shape[dim] = output
        weight = (coord - low.float()).reshape(shape)
        a = x.index_select(dim, low)
        x = a + (x.index_select(dim, high) - a) * weight
    return x


def inception_graph(path):
    import numpy as np
    from tensorboard.compat.proto.graph_pb2 import GraphDef
    from tensorboard.compat.proto.types_pb2 import DT_FLOAT, DT_INT32

    frozen = GraphDef()
    frozen.ParseFromString(path.read_bytes())
    nodes = {n.name: n for n in frozen.node}
    graph = Graph()
    model = torch.nn.Module()
    values = {"ExpandDims": graph.placeholder("images")}
    call = graph.call_function

    def constant(name):
        value = nodes[name].attr["value"].tensor
        dtype, contents = {DT_FLOAT: (np.float32, value.float_val), DT_INT32: (np.int32, value.int_val)}[value.dtype]
        shape = tuple(d.size for d in value.tensor_shape.dim)
        data = np.frombuffer(value.tensor_content, dtype) if value.tensor_content else np.asarray(contents, dtype=dtype)
        if data.size == 1 and shape:
            return np.full(shape, data[0], dtype=dtype)
        return data.reshape(shape)

    def buffer(name, tensor):
        key = name.replace("/", "_")
        model.register_buffer(key, tensor.contiguous())
        return graph.get_attr(key)

    def convert(name):
        if name in values:
            return values[name]
        node = nodes[name]
        inputs = [x.split(":")[0] for x in node.input if not x.startswith("^")]
        attr = node.attr
        op = node.op
        if op == "Concat":
            assert int(constant(inputs[0])) == 3
            out = call(torch.cat, (tuple(convert(i) for i in inputs[1:]), 1))
        else:
            x = convert(inputs[0])
            if op == "ResizeBilinear":
                assert not attr["align_corners"].b and not attr["half_pixel_centers"].b
                out = call(legacy_resize, (x, tuple(map(int, constant(inputs[1])))))
            elif op in ("Sub", "Mul"):
                out = call(operator.sub if op == "Sub" else operator.mul, (x, float(constant(inputs[1]))))
            elif op == "Conv2D":
                w = torch.from_numpy(constant(inputs[1]).copy()).permute(3, 2, 0, 1)
                stride = tuple(attr["strides"].list.i[1:3])
                pad = attr["padding"].s.decode().lower()
                assert pad == "valid" or stride == (1, 1)
                out = call(F.conv2d, (x, buffer(inputs[1], w), None, stride, pad))
            elif op == "BatchNormWithGlobalNormalization":
                mean, var, beta, gamma = [torch.from_numpy(constant(i).copy()) for i in inputs[1:]]
                gain = (var + attr["variance_epsilon"].f).rsqrt()
                if attr["scale_after_normalization"].b:
                    gain *= gamma
                a = buffer(name + "_gain", gain.reshape(1, -1, 1, 1))
                b = buffer(name + "_bias", (beta - mean * gain).reshape(1, -1, 1, 1))
                out = call(operator.add, (call(operator.mul, (x, a)), b))
            elif op in ("AvgPool", "MaxPool"):
                k = tuple(attr["ksize"].list.i[1:3])
                stride = tuple(attr["strides"].list.i[1:3])
                same = attr["padding"].s == b"SAME"
                assert not same or stride == (1, 1)
                pad = tuple(i // 2 for i in k) if same else 0
                out = (
                    call(F.avg_pool2d, (x, k, stride, pad, False, False))
                    if op == "AvgPool"
                    else call(F.max_pool2d, (x, k, stride, pad))
                )
            elif op == "Identity":
                out = x
            elif op == "Relu":
                out = call(torch.relu, (x,))
            else:
                raise ValueError(f"Unsupported frozen Inception node {name}: {op}")
        values[name] = out
        return out

    graph.output(graph.call_method("flatten", (convert("pool_3"), 1)))
    return GraphModule(model, graph).eval()
