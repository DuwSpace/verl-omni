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

import asyncio
from unittest.mock import Mock

import pytest

from verl_omni.utils.reward_score.geneval_reward import GenEvalNativeModel


def test_close_drains_partial_batch_and_reaps_process():
    async def run():
        model = object.__new__(GenEvalNativeModel)
        model.queue = asyncio.Queue()
        model.batch_size = 4
        model.consumer = None
        model._close_task = None
        model.channel = Mock()
        model.process = Mock()
        model.process.poll.return_value = None
        model.score_batch = lambda items: [metadata for _, metadata, _ in items]

        first = asyncio.create_task(model.infer(None, {"score": 0.5}))
        cancelled = asyncio.create_task(model.infer(None, {"score": 0.0}))
        await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.wait_for(asyncio.gather(model.close(), model.close()), timeout=5)
        assert await first == {"score": 0.5}
        assert cancelled.cancelled()
        with pytest.raises(RuntimeError, match="closing"):
            await model.infer(None, {})
        model.channel.send.assert_called_once_with(None)
        model.channel.close.assert_called_once_with()
        model.process.wait.assert_called_once_with()

    asyncio.run(run())


def test_close_sentinel_cannot_enter_a_score_batch():
    async def run():
        model = object.__new__(GenEvalNativeModel)
        model.queue = asyncio.Queue()
        model.batch_size = 4
        done = asyncio.get_running_loop().create_future()
        model.queue.put_nowait((None, {"score": 1.0}, done))
        model.queue.put_nowait(None)
        model.score_batch = lambda items: [metadata for _, metadata, _ in items]
        await asyncio.wait_for(model.consume(), timeout=2)
        assert await done == {"score": 1.0}

    asyncio.run(run())
