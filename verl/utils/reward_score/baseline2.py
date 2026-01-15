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
"""
这个文件的设计逻辑是 def 若干个分开的 reward，最后合到compute_score()里面
"""

import re
import json

import re
import json

def compute_score(solution_str, ground_truth, extra_info):
    """
    综合打分函数 (宁缺毋滥版)
    Args:
        solution_str: 模型生成的完整字符串
        ground_truth: 期望的最终结论，例如 "\nResult: Passed"
        extra_info: 包含 detailed error info 的字典
    """
    # 1. 切分思考过程
    answer_content = solution_str.split("</think>")[-1]

    # 2. 计算基础 Verdict 分数 (Result: Passed/Failed)
    verdict_score_val = calculate_verdict_score(answer_content, ground_truth)
    
    # 3. 计算详细分析分数 (加入严格惩罚与 RE 宽容)
    # Returns: (score, has_false_positive)
    analysis_score_val, has_false_positive = strict_analysis_score(answer_content, extra_info)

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
    #    - 如果模型啥都没预测出来 (Empty Pred) -> Total = 0 (或者保留基础分？这里按"宁缺毋滥"理解，
    #      如果判定Failed但说不出原因，通常价值较低，建议扣除或只给一半。这里暂定扣除，逼它输出原因)
    
    gt_is_passed = "passed" in ground_truth.lower()
    
    final_score = 0.0

    if has_false_positive:
        # 惩罚 1：如果有误判（瞎编错误类型），直接 0 分
        print(f"Penalty: False Positive detected. Score reset to 0.")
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
                # 策略：如果不光Verdict对了，分析也得沾边才给分，那就给0
                # 如果稍微宽容一点，可以给 0.5 * verdict_score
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
    严格评分逻辑：
    1. 误判惩罚：只要有一个 False Positive，has_false_positive = True。
    2. RE 宽容：Runtime Error 如果行号不对但类型对，算 0.5 分，且不算误判。
    
    Returns:
        (total_score, has_false_positive)
    """
    pred_error_types = extract_error_info(solution_str)
    gt_error_types = extra_info.get("error_types", [])

    # ---------------- 辅助：标准化 ----------------
    def normalize_error(err):
        e_type = err.get("type", "")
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

    # 构建预测列表 (不去重，为了防止模型通过重复输出刷分，我们在计分时控制)
    # 但为了逻辑简单，先去重
    pred_set = set(normalize_error(pred) for pred in pred_error_types)

    score = 0.0
    has_false_positive = False
    
    # 记录已经匹配过的 GT，防止同一个 GT 被多次匹配
    matched_gt_strict = set()
    
    

    for p_item in pred_set:
        p_type, p_line = p_item
        
        # 1. 尝试严格匹配
        if p_item in gt_strict_set:
            score += 1.0
            matched_gt_strict.add(p_item) # 标记已消耗
            continue
            
        # 2. 如果严格匹配失败，检查是否是 Runtime Error 的宽容匹配
        if p_type == "Runtime Error":
            # 检查 GT 里是否有 Runtime Error
            # 注意：这里简单的逻辑是只要 GT 有 RE 就算对。
            # 更复杂的逻辑是：确保这个 GT RE 还没被上面的 strict match 消耗掉。
            # 这里简化处理：只要 GT 包含 RE，且模型预测了 RE (行号错了)，给 0.5 分
            if "Runtime Error" in gt_types_only:
                print(f"Partial Match: Runtime Error with wrong line {p_line}. (+0.5)")
                score += 0.5
                continue
        
        # 3. 如果都不是 -> 判定为误判 (False Positive)
        print(f"False Positive detected: {p_item}")
        has_false_positive = True
    
    # 如果有误判，强制把分析分归零 (外部函数会进一步处理 Verdict 分数)
    if has_false_positive:
        score = 0.0
        
    return score, has_false_positive


def extract_error_info(response_text: str) -> list:
    """保持不变"""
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