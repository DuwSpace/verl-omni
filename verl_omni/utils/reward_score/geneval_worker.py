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

"""Run the upstream GenEval oracle with its pinned MMDetection and OpenCLIP environment."""

import os
import sys
import traceback
from multiprocessing.connection import Connection
from unittest.mock import patch


def worker(channel, device_name):
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import cv2  # noqa: F401 - Load headless OpenCV before importing optional vision integrations.
    import torch
    import torch_npu  # noqa: F401 (register Ascend backend)
    from flow_grpo import gen_eval

    device = torch.device(device_name)
    if device.type != "npu":
        raise ValueError(f"Expected an NPU, got {device}")
    torch.npu.set_device(device)
    init_detector = gen_eval.init_detector

    def send_inputs(module, args, kwargs):
        # MMDetection 2.x scatters image tensors automatically only for CUDA.
        kwargs["img"] = [image.to(device) for image in kwargs["img"]]
        return args, kwargs

    def init_on_npu(*args, **kwargs):
        detector = init_detector(*args, **kwargs)
        detector.register_forward_pre_hook(send_inputs, with_kwargs=True)
        return detector

    with patch.object(gen_eval, "init_detector", init_on_npu):
        score = gen_eval.load_geneval(device)
    channel.send(("ready", None))
    while True:
        try:
            batch = channel.recv()
        except EOFError:
            return
        if batch is None:
            return
        images, metadata = zip(*batch, strict=True)
        scores, _, strict, _, _ = score(list(images), list(metadata), only_strict=True)
        channel.send(
            ("ok", [{"score": float(s), "geneval_strict": float(h)} for s, h in zip(scores, strict, strict=True)])
        )


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as conn:
        try:
            worker(conn, sys.argv[2])
        except Exception:
            conn.send(("error", traceback.format_exc()))
            raise
