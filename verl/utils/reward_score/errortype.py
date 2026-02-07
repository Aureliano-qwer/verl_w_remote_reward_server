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
    
    # 3. 计算详细分析分数 & 幻觉检查
    analysis_score_val, has_false_positive = strict_analysis_score(solution_str, extra_info)

    # ================= 核心策略：宁缺毋滥 (Strict Mode) =================
    # 逻辑表：
    # Case A: GT是Passed。
    #    - 此时 extra_info 为空。
    #    - 如果模型预测了错误 -> has_false_positive=True -> Total=0 (惩罚幻觉)
    #    - 如果模型没预测错误 -> Total = verdict_score (1.0)
    
    # Case B: GT是Failed。
    #    - 如果模型出现了误判 (False Positive) -> Total=0 (连坐，扣除基础分)
    #    - 如果模型全都预测对了 (Perfect) -> Total = 1.0 + analysis_score
    #    - 如果模型预测对了一部分，且没有瞎编 -> Total = 1.0 + analysis_score
    #    - 如果模型啥都没预测出来 (Empty Pred) -> Total = 0
    
    gt_is_passed = "passed" in ground_truth.lower()
    
    final_score = 0.0

    if has_false_positive:
        # 惩罚：如果有误判（瞎编错误类型），直接 -0.5 分
        print(f"Penalty: False Positive detected. Score reset to -0.5.")
        final_score = -0.5
    else:
        # 没有误判的情况下
        if gt_is_passed:
            # 标准答案是 Passed，且模型没有瞎编错误 -> 拿基础分
            final_score = verdict_score_val
        else:
            # 标准答案是 Failed
            if analysis_score_val > 0:
                # 模型指出了至少一个正确的错误 -> 基础分 + 分析分
                final_score = verdict_score_val + analysis_score_val
            else:
                # 模型判了 Failed 但没说对任何原因（或者预测列表为空）
                # 判 Failed 但说不出原因，价值较低，扣除分数逼它输出原因
                print(f"Penalty: Correct Verdict but no valid analysis. Score reset to 0.")
                final_score = 0.0

    print(f"Verdict: {verdict_score_val}, Analysis: {analysis_score_val}, FP: {has_false_positive} -> Total: {final_score}")
    return final_score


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


def strict_analysis_score(solution_str, extra_info):
    """
    严格评分逻辑
    """
    pred_error_types = extract_error_info(solution_str)
    gt_error_types = extra_info.get("error_types", [])

    # ---------------- 辅助：标准化 (增加了格式防御) ----------------
    def normalize_error(err):
        # 1. 过滤非字典格式 (防止 AttributeError: 'str' object has no attribute 'get')
        if not isinstance(err, dict):
            return ("Invalid_Format", "None")
            
        # 2. 强制转换 type 为字符串 (防止 TypeError: unhashable type: 'list')
        raw_type = err.get("type", "")
        e_type = str(raw_type)

        e_line = err.get("line")
        # 统一转字符串处理
        if e_line is not None:
            e_line = str(e_line)
        else:
            e_line = "None"
        
        # 非 RE/CE 忽略行号
        if e_type not in ["Runtime Error", "Compilation Error"]:
            e_line = "None"
        return (e_type, e_line)

    # 构建 GT 集合
    # 1. 严格集合：(Type, Line)
    gt_strict_set = set(normalize_error(gt) for gt in gt_error_types)
    # 2. 宽容集合：只存 Type (用于 RE 的 Fuzzy Match)
    gt_types_only = [gt.get("type") for gt in gt_error_types]

    # 构建预测列表
    pred_set = set(normalize_error(pred) for pred in pred_error_types)

    score = 0.0
    has_false_positive = False
    
    # 记录已经匹配过的 GT (虽然你的原始逻辑里这里定义了但没用到 remove，我保持原样)
    matched_gt_strict = set()

    for p_item in pred_set:
        p_type, p_line = p_item
        
        # 0. 过滤掉格式错误的项
        if p_type == "Invalid_Format":
            # 格式不对视为误判，或者你可以选择忽略 continue
            # 这里按照 strict 模式，算作误判
            print(f"False Positive detected (Invalid Format): {p_item}")
            has_false_positive = True
            continue

        # 1. 尝试严格匹配
        if p_item in gt_strict_set:
            score += 1.0
            matched_gt_strict.add(p_item) 
            continue
            
        # 2. 如果严格匹配失败，检查是否是 Runtime Error 的宽容匹配
        if p_type == "Runtime Error":
            if "Runtime Error" in gt_types_only:
                print(f"Partial Match: Runtime Error with wrong line {p_line}. (+0.5)")
                score += 0.5
                continue
        
        # 3. 如果都不是 -> 判定为误判 (False Positive)
        print(f"False Positive detected: {p_item}")
        has_false_positive = True
    
    if has_false_positive:
        score = 0.0
        
    return score, has_false_positive


def extract_error_info(response_text: str) -> list:
    """保持不变 (你的原始版本)"""
    section_match = re.search(r"(Section 2|Error Prediction).*?(Section 3|Verdict|$)", response_text, re.DOTALL | re.IGNORECASE)
    search_text = section_match.group(0) if section_match else response_text

    code_block_pattern = r"```(?:json)?\s*(\[.*?\])\s*```"
    match = re.search(code_block_pattern, search_text, re.DOTALL)

    json_str = None
    if match:
        json_str = match.group(1)
    else:
        raw_list_pattern = r"(\[\s*{.*?}\s*\])"
        match = re.search(raw_list_pattern, search_text, re.DOTALL)
        if match:
            json_str = match.group(1)

    if json_str:
        try:
            error_list = json.loads(json_str)
            if isinstance(error_list, list):
                return error_list
        except:
            pass
    return []