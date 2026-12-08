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

"""Resolve SD3 attention, adaptive layer normalization and feed-forward projections."""


def linear_targets(transformer):
    from torch.nn import Linear

    targets = {}
    for name, module in transformer.named_modules():
        classes = {cls.__name__ for cls in type(module).__mro__}
        if classes & {"Attention", "JointAttention", "SD3Attention"}:
            family = "attention"
        elif any(cls.startswith(("AdaLayerNorm", "SD35AdaLayerNorm")) for cls in classes):
            family = "adaln"
        elif "FeedForward" in classes:
            family = "ffn"
        else:
            continue
        for child, layer in module.named_modules():
            if isinstance(layer, Linear):
                targets[f"{name}.{child}"] = family
    if set(targets.values()) != {"attention", "adaln", "ffn"}:
        raise ValueError("incomplete SD3 LoRA target coverage")
    return dict(sorted(targets.items()))
