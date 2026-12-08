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

"""Use the published GuidanceNFT GenEval reward on Ascend reward workers."""

import asyncio
import json
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

from PIL import Image


class GenEvalNativeModel:
    def __init__(self, device, reward_python, batch_size=4):
        if batch_size < 1:
            raise ValueError("GenEval batch size must be positive")
        parent, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [reward_python, str(Path(__file__).with_name("geneval_worker.py")), str(child.fileno()), str(device)],
                pass_fds=(child.fileno(),),
            )
        except OSError:
            parent.close()
            raise
        finally:
            child.close()
        self.channel = Connection(parent.detach())
        self.batch_size = batch_size
        self.queue = asyncio.Queue()
        self.consumer = None
        self._close_task = None
        try:
            self.receive()
        except Exception:
            self.channel.close()
            self.process.wait()
            raise

    def receive(self):
        try:
            status, data = self.channel.recv()
        except EOFError as exc:
            raise RuntimeError(f"GenEval scorer exited with status {self.process.poll()}") from exc
        if status == "error":
            raise RuntimeError(data)
        return data

    def score_batch(self, items):
        self.channel.send([(image.convert("RGB"), meta) for image, meta, _ in items])
        return self.receive()

    async def consume(self):
        while True:
            first = await self.queue.get()
            if first is None:
                return
            items = [first]
            await asyncio.sleep(0)
            stopping = False
            while len(items) < self.batch_size and not self.queue.empty():
                item = self.queue.get_nowait()
                if item is None:
                    stopping = True
                    break
                items.append(item)
            try:
                results = await asyncio.to_thread(self.score_batch, items)
                if len(results) != len(items):
                    raise ValueError("GenEval returned the wrong number of scores")
            except Exception as exc:
                for _, _, future in items:
                    if not future.done():
                        future.set_exception(exc)
            else:
                for (_, _, future), result in zip(items, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            if stopping:
                return

    async def infer(self, image, metadata):
        if self._close_task is not None:
            raise RuntimeError("GenEval scorer is closing")
        if self.consumer is None:
            self.consumer = asyncio.create_task(self.consume())
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((image, metadata, future))
        return await future

    async def close(self):
        """Drain accepted requests and release the scoring process exactly once."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._shutdown())
        await asyncio.shield(self._close_task)

    async def _shutdown(self):
        try:
            if self.consumer is not None:
                self.queue.put_nowait(None)
                await self.consumer
        finally:
            try:
                if self.process.poll() is None:
                    self.channel.send(None)
            finally:
                self.channel.close()
                await asyncio.to_thread(self.process.wait)


async def compute_score_geneval_native(solution_image, ground_truth, reward_model, **kwargs):
    from verl_omni.utils.reward_score.pickscore_reward import _to_pil_hwc

    metadata = json.loads(ground_truth)
    image = solution_image if isinstance(solution_image, Image.Image) else _to_pil_hwc(solution_image)
    return await reward_model.infer(image=image, metadata=metadata)
