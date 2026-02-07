import re

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """
    简化版综合打分：
    1. 格式分 (Format Reward): 强迫模型输出规定的思维链结构。
    2. 结果分 (Outcome Reward): 只看最终 Result 是否命中 GT。
    
    Args:
        solution_str: 模型生成的完整文本
        ground_truth: 期望的结论字符串 (e.g., "Result: Passed" 或只是 "Passed")
        extra_info: 即使为空也没关系，本版本不需要详细错误信息
    """
    
    # --- 1. 格式奖励 (Format Reward) ---
    # 作用：防止模型偷懒，必须写出 Phase 1/2/3 的分析过程才能拿分
    # 权重建议：0.4 (格式是手段)
    fmt_score = calculate_format_score(solution_str)
    
    # 熔断机制：如果格式完全崩坏（比如连 Phase 1 都没有），直接截断，防止模型乱猜对结果拿分
    # 这能加速模型收敛到规定的格式上
    if fmt_score < 0.3:
        print(f"Format Validation Failed. Score: {fmt_score}")
        return fmt_score * 0.4

    # --- 2. 结果奖励 (Outcome Reward) ---
    # 作用：只要 Verdict 对了就给分
    # 权重建议：0.6 (结果是目的)
    res_score = calculate_result_score(solution_str, ground_truth)
    
    # --- 3. 总分 ---
    final_score = (fmt_score * 0.4) + (res_score * 0.6)
    
    return final_score


def calculate_format_score(text):
    """
    严格的格式检查器。
    我们不检查它写了什么内容，只检查它是否按要求分块了。
    """
    score = 0.0
    total_checks = 4.0
    
    # Check 1: 必须包含三个阶段的标题 (1.0分)
    # 使用正则表达式以防大小写或空格差异
    if re.search(r"### Phase 1: Line-by-Line Audit", text, re.IGNORECASE): 
        score += 0.33
    if re.search(r"### Phase 2: Global Assessment", text, re.IGNORECASE): 
        score += 0.33
    if re.search(r"### Phase 3: Final Verdict", text, re.IGNORECASE): 
        score += 0.34
        
    # Check 2: Phase 1 必须包含行级分析结构 (1.0分)
    # 检查是否至少出现了一次 "**Line X:**" 且紧跟 "1. **Function:**"
    # 这证明模型确实进入了逐行扫描模式
    line_structure = r"\*\*Line \d+:\*\*.*?\n\s*1\. \*\*Function:\*\*"
    if re.search(line_structure, text, re.DOTALL):
        score += 1.0
    
    # Check 3: Phase 2 必须包含全局评估点 (1.0分)
    # 检查是否有 "1. Executability:" 这种列表项
    if re.search(r"1\. \*\*Executability:\*\*", text) and re.search(r"2\. \*\*Time Complexity:\*\*", text):
        score += 1.0
        
    # Check 4: 结尾必须有标准的结论行 (1.0分)
    if re.search(r"^Result:\s*(Passed|Failed)\s*$", text, re.MULTILINE | re.IGNORECASE):
        score += 1.0
        
    return score / total_checks


def calculate_result_score(solution_str, ground_truth):
    """
    极简结果匹配：只看 Passed/Failed
    """
    # 1. 从模型输出中提取 Result
    # 找最后一个匹配的 Result，防止中间分析提到 Result 造成干扰
    matches = re.findall(r"Result:\s*(Passed|Failed)", solution_str, re.IGNORECASE)
    
    if not matches:
        return 0.0 # 没写结论，0分
        
    pred_verdict = matches[-1].strip().lower()
    
    # 2. 清洗 Ground Truth
    # GT 可能是 "Result: Failed" 也可能只是 "Failed"
    clean_gt = ground_truth.replace("Result:", "").strip().lower()
    
    # 3. 比对
    if pred_verdict == clean_gt:
        return 1.0
    
    return 0.0