import re
import json

# ================= 配置区域 (方便调整权重) =================
WEIGHT_VERDICT_CORRECT = 1.0   # 结论正确的得分
WEIGHT_ERROR_TP = 1.0          # 猜对一个错误类型的得分 (True Positive)
WEIGHT_ERROR_FP = -1.0         # 猜错一个错误类型的扣分 (False Positive)
MIN_ERROR_SCORE = 0.0          # 错误分析部分的最低得分下限
# ==========================================================

def compute_score(data_source, solution_str, ground_truth, extra_info):
    """
    主打分函数
    Args:
        solution_str: 模型输出的完整文本
        ground_truth: 期望的结论字符串 (如 "Result: Passed")
        extra_info: 包含真实错误列表的字典 (key: "error_types")
    """
    # 1. 提取模型思考后的正文
    # 防御性编程：防止没有 <think> 标签时报错
    if "</think>" in solution_str:
        answer_content = solution_str.split("</think>")[-1]
    else:
        answer_content = solution_str

    # 2. 计算结论分 (独立计算)
    try:
        verdict_score = get_verdict_score(answer_content, ground_truth)
    except Exception:
        verdict_score = 0.0

    # 3. 计算错误分析分 (独立计算)
    # 【新增】最外层 try-except，确保 error 分析崩了不影响结论分，也不会让程序挂掉
    analysis_score = MIN_ERROR_SCORE
    try:
        gt_errors = extra_info.get("error_types", [])
        analysis_score = get_error_score(answer_content, gt_errors)
    except Exception as e:
        # 可选：打印日志方便排查，但不要 raise
        # print(f"[Warning] Error analysis failed: {e}")
        analysis_score = MIN_ERROR_SCORE 

    # 4. 总分汇总
    total_score = verdict_score + analysis_score
    
    return total_score


def get_verdict_score(answer_content, ground_truth):
    """
    子函数：判断结论是否正确
    逻辑：提取 Result: Passed/Failed 进行比对，对上得 1 分，否则 0 分
    """
    # 提取模型输出的 verdict
    pattern = r"Result:\s*(Passed|Failed)"
    matches = re.findall(pattern, answer_content, re.IGNORECASE)
    
    if not matches:
        return 0.0
    
    model_verdict = matches[-1].strip().lower()
    
    if not ground_truth:
        return 0.0

    gt_clean = ground_truth.strip().replace("Result:", "").strip().lower()
    
    if model_verdict == gt_clean:
        return WEIGHT_VERDICT_CORRECT
    
    return 0.0


def get_error_score(answer_content, gt_error_list):
    """
    子函数：判断错误类型猜测的准确性
    逻辑：
        - 猜对 (交集) 每个 +1
        - 猜错 (模型有但GT没有) 每个 -1
        - 最低 0 分
    """
    # 1. 提取并标准化模型的预测
    raw_pred_list = extract_error_info(answer_content)
    
    # 【修改点】: 这里虽然 normalize_error 内部有保护，
    # 但如果 raw_pred_list 本身不是列表（比如是 None），这里会报错，所以再加一层保护
    if not isinstance(raw_pred_list, list):
        return MIN_ERROR_SCORE

    # 使用 set 推导式，normalize_error 现在会返回安全的元组
    pred_set = set(normalize_error(item) for item in raw_pred_list)
    
    # 2. 标准化 GT 数据 (假设 GT 数据总是格式良好的，但为了保险也可以保护一下)
    gt_set = set()
    for item in gt_error_list:
        norm_item = normalize_error(item)
        # 只有当 GT 数据有效时才加入集合
        if norm_item != ("INVALID_FORMAT", "None"):
            gt_set.add(norm_item)
    
    # 3. 计算交集和差集
    # 过滤掉那些格式错误的预测（"INVALID_FORMAT"），避免它们被计入 FP 扣分
    # (或者你也可以选择保留它们作为 FP 进行惩罚，这里我选择保留作为惩罚)
    
    tp_count = len(pred_set.intersection(gt_set))
    fp_count = len(pred_set.difference(gt_set))
    
    # 4. 计算得分
    score = (tp_count * WEIGHT_ERROR_TP) + (fp_count * WEIGHT_ERROR_FP)
    
    return max(score, MIN_ERROR_SCORE)


def normalize_error(error_item):
    """
    【核心修改点】使用 try-except 确保这一步永远不报错
    如果不符合格式，返回一个特殊的元组，确保不得分
    """
    try:
        # 尝试把它当作字典处理
        # 如果 error_item 是字符串 (str)，调用 .get() 会抛出 AttributeError
        # 如果 error_item 是 None，也会抛出 AttributeError
        e_type = error_item.get("type", "").strip()
        e_line = error_item.get("line")
        
        # 转字符串处理
        if e_line is not None:
            e_line = str(e_line)
        else:
            e_line = "None"
            
        # 对于不需要行号的错误，忽略行号
        if e_type not in ["Runtime Error", "Compilation Error"]:
            e_line = "None"
            
        return (e_type, e_line)
        
    except (AttributeError, TypeError, Exception):
        # 如果发生任何错误（比如 item 是字符串、整数、None 等）
        # 返回一个绝对不会匹配到 GT 的特殊值
        # 这样既不会 Crash，也不会给它瞎蒙得分
        return ("INVALID_FORMAT", "None")


def extract_error_info(response_text: str) -> list:
    """
    提取 JSON 列表，增加了 try-except 保护
    """
    try:
        if not response_text:
            return []

        # 缩小搜索范围
        section_match = re.search(r"(Section 2|Error Prediction).*?(Section 3|Verdict|$)", response_text, re.DOTALL | re.IGNORECASE)
        search_text = section_match.group(0) if section_match else response_text

        json_str = None
        
        # 模式 1: Code Block
        code_block_pattern = r"```(?:json)?\s*(\[.*?\])\s*```"
        match = re.search(code_block_pattern, search_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        
        # 模式 2: 裸列表
        if not json_str:
            raw_list_pattern = r"(\[\s*{.*?}\s*\])"
            match = re.search(raw_list_pattern, search_text, re.DOTALL)
            if match:
                json_str = match.group(1)

        if json_str:
            # 这里的 loads 可能会失败
            parsed_data = json.loads(json_str)
            
            # 确保解析出来的是个列表，如果解析出字典或其他东西，视为无效
            if isinstance(parsed_data, list):
                return parsed_data
                
    except (json.JSONDecodeError, Exception):
        # 解析失败，返回空列表，得分为 0 (或 MIN)
        pass

    return []