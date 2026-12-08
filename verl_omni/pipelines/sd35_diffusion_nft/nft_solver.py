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

"""Deterministic DPM-Solver++(2M) in the flow parameterization used by GuidanceNFT."""

import math


def dpm2_step(state, velocity, sigmas, index, previous_x0):
    sigma, target = sigmas[index : index + 2]
    x0 = state - sigma * velocity
    if target == 0:
        return x0, x0
    ratio = target / sigma
    weight = (1 - target) - ratio * (1 - sigma)
    if previous_x0 is None:
        return ratio * state + weight * x0, x0

    def log_snr(s):
        return math.log1p(-s) - math.log(s) if s < 1 else -math.inf

    current = log_snr(sigma)
    correction = (log_snr(target) - current) / (current - log_snr(sigmas[index - 1]))
    return ratio * state + weight * x0 + 0.5 * weight * correction * (x0 - previous_x0), x0
