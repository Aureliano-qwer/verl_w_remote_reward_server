# Copyright 2024 Bytedance Ltd. and/or its affiliates
# ... (License header omitted) ...

import re
import json
import math

def compute_score(data_source, solution_str, ground_truth, extra_info):
    """
    综合打分函数 (乘法倍率版)
    核心思想：长度不再是独立的加分项，而是对“正确分析”的放大器。
    """
    # 1. 提取内容
    answer_content = solution_str.split("</think>")[-1]

    # 2. 计算基础 Verdict (Passed/Failed)
    verdict_score_val = calculate_verdict_score(answer_content, ground_truth)
    
    # 3. 计算详细分析分数 & 幻觉检查
    analysis_score_val, has_false_positive = strict_analysis_score(answer_content, extra_info)

    # 4. 计算长度系数 (0.0 ~ 1.0 的平滑系数)
    # 注意：这里返回的不再是直接的分数，而是一个系数
    length_factor, word_count = calculate_length_factor(solution_str)

    # ================= 核心策略：逻辑门控与乘法激励 =================
    
    final_score = 0.0
    gt_is_passed = "passed" in ground_truth.lower()
    
    # --- 场景 1: 出现幻觉 (False Positive) ---
    if has_false_positive:
        # 只要乱报错，直接扣分，不听解释
        print(f"Penalty: False Positive detected. Score reset to -0.5.")
        return -0.5

    # --- 场景 2: GT 是 Passed ---
    if gt_is_passed:
        if verdict_score_val > 0:
            # 判对了 Passed
            # 对于 Passed 案例，我们无法验证具体的 Analysis 点（因为没有错误列表）。
            # 所以这里保持“加法”逻辑，但给予适度奖励，鼓励 Dry Run 验证过程。
            # 基础分 1.0 + 长度系数 * 0.5 (最多 1.5 分)
            final_score = 1.0 + (length_factor * 0.5)
            print(f"GT=Passed | Correct. Base: 1.0 + LenBonus: {length_factor * 0.5:.2f}")
        else:
            # 判错了
            final_score = 0.0

    # --- 场景 3: GT 是 Failed (关键场景，占 80% 数据) ---
    else:
        if verdict_score_val == 0:
            # 连结果都判错了 (判成 Passed)
            final_score = 0.0
            
        else:
            # 结果判对了 (Result: Failed)
            # 策略：单纯猜对 Failed 不值钱，给低分。值钱的是 Analysis。
            
            base_verdict_reward = 0.2 # 降低纯猜对的收益 (从 1.0 降到 0.2)
            
            if analysis_score_val > 0:
                # 【核心修改】乘法逻辑
                # 公式：基础分 + 分析分 * (1 + 长度系数)
                # 含义：如果你找到了 Bug，你解释得越详细（Length Factor 越高），你的分析分就越值钱（最高翻倍）。
                
                # 例1：分析对了(1.0)，写得短(Factor=0.1) -> 0.2 + 1.0 * 1.1 = 1.3
                # 例2：分析对了(1.0)，写得长(Factor=1.0) -> 0.2 + 1.0 * 2.0 = 2.2 (高分!)
                
                final_score = base_verdict_reward + analysis_score_val * (1.0 + length_factor)
                print(f"GT=Failed | Hit Bug! Base: {base_verdict_reward}, Ana: {analysis_score_val}, Multiplier: {1.0+length_factor:.2f}")
            
            else:
                # 判了 Failed 但没说对原因 (Analysis=0)
                # 这种情况下，Length Factor 乘的是 0，所以长度再长也没用。
                final_score = base_verdict_reward
                print(f"GT=Failed | Lucky Guess (No valid analysis). Score: {final_score}")

    print(f"Words: {word_count}, LenFactor: {length_factor:.2f} -> Final Score: {final_score}")
    return final_score


def calculate_length_factor(text, target_len=1500, scale=400):
    """
    使用 Sigmoid 函数计算长度系数 (0.0 ~ 1.0)。
    平滑梯度，避免硬阈值带来的局部极小值坑。
    
    Args:
        target_len: Sigmoid 的中心点 (达到 0.5 系数的位置)。
                    建议设为 1200~1500，对应你期望的复杂 CoT 长度。
        scale: 控制坡度。越小越陡，越大越平。400 是一个比较平缓的值。
    """
    # 简单的分词统计
    clean_text = re.sub(r'```.*?```', '', text, flags=re.DOTALL) 
    clean_text = re.sub(r'\W+', ' ', clean_text)
    count = len(clean_text.split())
    
    # 极短惩罚 (小于 200 词直接 0 系数，防止极短回复干扰 Sigmoid 左侧)
    if count < 200:
        return 0.0, count
        
    # Sigmoid 计算
    # x = count, center = target_len
    # result range: (0, 1)
    
    # 我们希望 count=target_len 时系数是 0.5
    # count >> target_len 时系数趋近 1.0
    factor = 1 / (1 + math.exp(-(count - target_len) / scale))
    
    # 可选：线性映射，确保 factor 从 0 开始 (如果 count=200 时 sigmoid 不为 0)
    # 但通常 Sigmoid 在左侧本身就很小，直接用即可。
    
    return factor, count

def calculate_verdict_score(answer_content, ground_truth):
    """(保持不变)"""
    pattern = r"Result:\s*(Passed|Failed)"
    matches = re.findall(pattern, answer_content, re.IGNORECASE)
    if not matches: return 0.0
    final_verdict = matches[-1].strip()
    clean_gt = ground_truth.strip().replace("Result:", "").strip()
    if final_verdict.lower() == clean_gt.lower(): return 1.0
    return 0.0

def strict_analysis_score(solution_str, extra_info):
    """
    (保持不变，但建议加入我之前提到的 soft match 逻辑，这里先保留你原本的硬逻辑)
    """
    pred_error_types = extract_error_info(solution_str)
    gt_error_types = extra_info.get("error_types", [])

    def normalize_error(err):
        e_type = err.get("type", "")
        e_line = err.get("line")
        if e_line is not None: e_line = str(e_line)
        else: e_line = "None"
        if e_type not in ["Runtime Error", "Compilation Error"]: e_line = "None"
        return (e_type, e_line)

    gt_strict_set = set(normalize_error(gt) for gt in gt_error_types)
    gt_types_only = [gt.get("type") for gt in gt_error_types]
    pred_set = set(normalize_error(pred) for pred in pred_error_types)

    score = 0.0
    has_false_positive = False
    
    # 记录匹配
    for p_item in pred_set:
        p_type, p_line = p_item
        if p_item in gt_strict_set:
            score += 1.0
            continue
        # 宽容匹配 RE
        if p_type == "Runtime Error" and "Runtime Error" in gt_types_only:
            score += 0.5
            continue
        
        has_false_positive = True
    
    if has_false_positive:
        score = 0.0
        
    return score, has_false_positive

def extract_error_info(response_text: str) -> list:
    """(保持不变)"""
    section_match = re.search(r"(Section 2|Error Prediction).*?(Section 3|Verdict|$)", response_text, re.DOTALL | re.IGNORECASE)
    search_text = section_match.group(0) if section_match else response_text
    code_block_pattern = r"```(?:json)?\s*(\[.*?\])\s*```"
    match = re.search(code_block_pattern, search_text, re.DOTALL)
    json_str = None
    if match: json_str = match.group(1)
    else:
        raw_list_pattern = r"(\[\s*{.*?}\s*\])"
        match = re.search(raw_list_pattern, search_text, re.DOTALL)
        if match: json_str = match.group(1)
    if json_str:
        try:
            error_list = json.loads(json_str)
            if isinstance(error_list, list): return error_list
        except: pass
    return []