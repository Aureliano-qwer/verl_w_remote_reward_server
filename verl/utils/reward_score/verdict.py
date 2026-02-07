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

import re
import json

def compute_score(data_source, solution_str, ground_truth, extra_info):
    """
    综合打分函数 (原始逻辑 + 格式防御版)
    已移除长度奖励，仅保留 Verdict 和 Analysis 的严格判分逻辑
    """
    # 1. 切分思考过程
    # 如果没有 </think>，split 会返回原字符串，逻辑依然成立
    if "</think>" in solution_str:
        answer_content = solution_str.split("</think>")[-1]
    else:
        answer_content = solution_str

    # 2. 计算基础 Verdict 分数 (Result: Passed/Failed)
    verdict_score_val = calculate_verdict_score(answer_content, ground_truth)
    
    print(f"Verdict: {verdict_score_val}")
    return verdict_score_val


def calculate_verdict_score(answer_content, ground_truth):
    """
    独立的 Verdict 判分函数
    """
    pattern = r"Result:\s*(Passed|Failed)"
    matches = re.findall(pattern, answer_content, re.IGNORECASE)
    
    if not matches:
        return 0.0
    
    final_verdict = matches[-1].strip()
    clean_gt = ground_truth.strip().replace("Result:", "").strip()
    
    if final_verdict.lower() == clean_gt.lower():
        return 1.0
    return 0.0