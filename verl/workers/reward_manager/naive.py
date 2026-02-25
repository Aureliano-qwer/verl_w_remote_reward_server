# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Any, Set

import aiohttp
import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@dataclass
class CallScoreFuncInput:
    data_source: str
    solution_str: str
    ground_truth: str
    extra_info: str
    prompt_str: str
    response_str: str
    valid_response_length: int


@dataclass
class ScoreFuncOutput:
    score: float
    detail: dict


# === 异步请求函数 ===
async def async_call_online_reward_model(url: str, session: aiohttp.ClientSession, **kwargs):
    try:
        headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
        }
        json_data = {**kwargs}

        # 直接使用传入的 session，复用连接池
        async with session.post(url, headers=headers, json=json_data) as response:
            if response.status != 200:
                # 可以在这里打印错误日志，但为了不刷屏先注释掉
                return 0.0, {}
                
            res = await response.json()
            final_score = res.get("score")
            detail = res.get("details", {})
            if not isinstance(detail, dict):
                detail = {}
            return float(final_score), detail
            
    except Exception as e:
        # print(f"DEBUG: Async call failed: {e}")
        return 0.0, {}


# 同步 fallback 函数保持不变 (用于调试或单条测试)
def call_online_reward_model(url: str, **kwargs):
    async def _inner():
        async with aiohttp.ClientSession() as session:
            return await async_call_online_reward_model(url, session, **kwargs)
            
    try:
        loop = asyncio.get_event_loop()
        score, details = loop.run_until_complete(_inner())
        return score, details
    except Exception as e:
        return 0.0, {}


default_compute_score = call_online_reward_model

@register("naive")
class NaiveRewardManager(AbstractRewardManager):
    """The reward manager."""

    def __init__(
        self,
        reward_api,
        use_reward_api,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key="data_source",
        mode="train"
    ) -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
        """
        self.reward_api = reward_api
        self.use_reward_api = use_reward_api
        self.tokenizer = tokenizer 
        self.num_examine = num_examine 
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key 
        self.mode = mode
        
        # === [补丁 1: 防崩溃] 预设 Key ===
        # 强制告诉 Trainer 我们有哪些指标，防止因超时导致 Key 丢失引发崩溃
        self.observed_keys: Set[str] = {"final_score"}

    # === [优化 2] 增加 session 参数 (保留你的原版方法) ===
    async def async_compute_score(
        self, input_item: CallScoreFuncInput, session: aiohttp.ClientSession
    ) -> ScoreFuncOutput:
        try:
            score, detail = await async_call_online_reward_model(
                url=self.reward_api,
                session=session, # 透传 session
                data_source=input_item.data_source,
                solution_str=input_item.solution_str,
                ground_truth=input_item.ground_truth,
                extra_info=input_item.extra_info,
                prompt_str=input_item.prompt_str,
                response_str=input_item.response_str,
            )
            return ScoreFuncOutput(score=score, detail=detail)
        except Exception as e:
            print(f"Error computing score: {str(e)}")
            return ScoreFuncOutput(score=0.0, detail={})

    # === [优化 3] 在最外层创建 Session ===
    async def batch_compute_scores(
        self, input_list: List[CallScoreFuncInput], max_concurrency: int = 100
    ) -> List[ScoreFuncOutput]:
        
        # === [补丁 2: 延超时] ===
        # total=60: 给 Server 60秒时间处理（防止 46s 那种长请求被杀）
        # connect=5: 5秒连不上就报错
        timeout = aiohttp.ClientTimeout(total=300, connect=5)
        
        # 优化连接池设置
        connector = aiohttp.TCPConnector(limit=max_concurrency, limit_per_host=max_concurrency)
        
        # 在此处创建唯一的 Session
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            semaphore = asyncio.Semaphore(max_concurrency)

            async def bounded_compute_score(input_item: CallScoreFuncInput):
                async with semaphore: 
                    return await self.async_compute_score(input_item, session)

            tasks = [bounded_compute_score(input_item) for input_item in input_list]
            return await asyncio.gather(*tasks)

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        
        reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
        if reward_from_rm_scores is not None:
            return reward_from_rm_scores

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        
        already_print_data_sources = {}
        scorefuncinput_list: List[CallScoreFuncInput] = []

        # 1. 准备数据
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            original_source = data_item.non_tensor_batch["data_source"]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)
            response_str = response_str.split("</think>")[-1]
            
            
            # 自动加上后缀！
            # 如果 mode 是 "test"，它就会变成 "baseline3_test"
            # 如果 mode 是 "train"，它就会变成 "baseline3_train"
            # 这样 Server 端就能识别了！
            data_source = f"{original_source}_{self.mode}"

            scorefuncinput_list.append(
                CallScoreFuncInput(
                    data_source=data_source,
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                    prompt_str=prompt_str,
                    response_str=response_str,
                    valid_response_length=valid_response_length,
                )
            )

        # 2. 并行计算 (复用连接池)
        # === [补丁 3: 降并发] ===
        # 强制降为 16，这是解决卡顿和显存Swap的关键！
        score_funcoutput_list = asyncio.run(
            self.batch_compute_scores(scorefuncinput_list, max_concurrency=512)
        )

        # === [新增功能: 失败率监控] ===
        # 统计 detail 为空字典的请求数量，这代表了超时或报错
        failed_count = 0
        for output in score_funcoutput_list:
            if not output.detail: # 如果字典为空，说明请求失败
                failed_count += 1
        
        # 如果有失败，打印醒目的红色警告
        if failed_count > 0:
            print(f"\n{'!'*60}")
            print(f"⚠️  [Data Quality Alert] {failed_count}/{len(data)} requests FAILED!")
            print(f"    Action: Padded with 0.0 score.")
            print(f"    Reason: Timeout (>60s) or Server Error.")
            print(f"{'!'*60}\n")
        else:
            # 也可以打印一个成功的提示，让你安心
            print(f"✅ [Success] All {len(data)} requests processed successfully.")

        # 3. 收集 Key 并更新全局记忆
        current_batch_details = []
        for output in score_funcoutput_list:
            detail = output.detail if isinstance(output.detail, dict) else {}
            current_batch_details.append(detail)
            self.observed_keys.update(detail.keys())

        # 4. 填充 Tensor 和 打印
        already_print_data_sources = {}
        for i in range(len(data)):
            score = score_funcoutput_list[i].score
            valid_len = scorefuncinput_list[i].valid_response_length
            reward_tensor[i, valid_len - 1] = score
            
            ds = scorefuncinput_list[i].data_source
            if ds not in already_print_data_sources: already_print_data_sources[ds] = 0
            if already_print_data_sources[ds] < self.num_examine:
                already_print_data_sources[ds] += 1
                print(scorefuncinput_list[i].solution_str)

        # 5. [补丁 4: 数据对齐]
        reward_extra_info = {}
        for key in self.observed_keys:
            reward_extra_info[key] = [d.get(key, 0.0) for d in current_batch_details]

        # Debug 打印
        PRINT_SAMPLE_SIZE = 20
        data_len = len(data)
        random_id_list = (
            random.choices(list(range(data_len)), k=PRINT_SAMPLE_SIZE)
            if data_len > PRINT_SAMPLE_SIZE
            else list(range(data_len))
        )
        for temp_id in random_id_list:
            print(str(temp_id).center(80, "-"))
            print(score_funcoutput_list[temp_id])

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor, reward_extra_info