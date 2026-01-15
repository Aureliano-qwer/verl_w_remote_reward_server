import re
import json
import math

def compute_score(solution_str, ground_truth, extra_info):
    """
    综合打分函数 (宁缺毋滥 + 长度激励版)
    """
    # 1. 切分思考过程
    # 注意：如果你的模型输出包含 <think> 标签，确保这里提取的是包含分析过程的文本
    answer_content = solution_str.split("</think>")[-1]

    # 2. 计算基础 Verdict 分数
    verdict_score_val = calculate_verdict_score(answer_content, ground_truth)
    
    # 3. 计算详细分析分数 & 幻觉检查
    analysis_score_val, has_false_positive = strict_analysis_score(answer_content, extra_info)

    # 4. 【新增】计算长度激励分数
    # 只有当回答“有效”时，这个分数才会生效
    length_bonus, word_count = calculate_length_bonus(answer_content)

    # ================= 核心策略：宁缺毋滥 (Strict Mode) =================
    
    gt_is_passed = "passed" in ground_truth.lower()
    final_score = 0.0
    is_valid_response = False # 标记回答是否“有效”，用于决定是否发放长度奖

    if has_false_positive:
        # 惩罚 1：幻觉 (False Positive) -> 倒扣分，且不给长度分
        print(f"Penalty: False Positive detected. Score reset to -0.5.")
        final_score = -0.5
        is_valid_response = False
    else:
        # 没有误判
        if gt_is_passed:
            # GT=Passed, 模型没乱编 -> 基础分
            final_score = verdict_score_val
            # 只要Verdict对了且没幻觉，就算有效回答，可以拿长度奖（鼓励它解释为什么Pass）
            if verdict_score_val > 0:
                is_valid_response = True
        else:
            # GT=Failed
            if analysis_score_val > 0:
                # 命中正确错误 -> 基础分 + 分析分
                final_score = verdict_score_val + analysis_score_val
                is_valid_response = True
            else:
                # 没说出原因 -> 0分
                print(f"Penalty: Correct Verdict but no valid analysis. Score reset to 0.")
                final_score = 0.0
                is_valid_response = False

    # ================= 【新增】长度奖励叠加逻辑 =================
    # 只有在 response "有效" (is_valid_response=True) 时才叠加长度分
    # 这样可以防止模型通过“长篇大论的幻觉”或者“废话连篇的错误答案”来刷分
    
    if is_valid_response:
        print(f"Length Bonus Applied: +{length_bonus:.4f} (Words: {word_count})")
        final_score += length_bonus

    print(f"Verdict: {verdict_score_val}, Analysis: {analysis_score_val}, FP: {has_false_positive}, LenBonus: {length_bonus:.2f} -> Total: {final_score}")
    return final_score


def calculate_length_bonus(text, target_words=400, max_bonus=1.0):
    """
    计算长度奖励：
    1. 太短 (<50词): 稍微扣点分或不给分，防止极简回复。
    2. 增长期 (50-400词): 线性或对数增长。
    3. 饱和期 (>400词): 收益递减，防止模型啰嗦。
    
    Args:
        target_words: 达到满额奖励的目标词数（根据你的数据分布调整，代码分析通常需要300-500词）
        max_bonus: 最大能拿到的额外分数（建议设为 0.5 ~ 1.0，不要喧宾夺主）
    """
    # 简单的分词统计 (中英文兼容)
    # 过滤掉 markdown 符号和空白
    clean_text = re.sub(r'```.*?```', '', text, flags=re.DOTALL) # 可选：是否要把代码块算入长度？通常建议不算，只算分析文本
    clean_text = re.sub(r'\W+', ' ', clean_text)
    words = clean_text.split()
    count = len(words)
    
    if count < 50:
        return 0.0, count # 太短不给分
    
    # 线性封顶逻辑 (简单有效)
    # 达到 target_words 就拿满 max_bonus
    score = min(count / target_words, 1.0) * max_bonus
    
    # 或者使用对数逻辑 (鼓励写长，但越长收益越低)
    # score = math.log(1 + count) / math.log(1 + target_words) * max_bonus
    # score = min(score, max_bonus)
    
    return score, count

# (calculate_verdict_score, strict_analysis_score, extract_error_info 保持不变)
# ... 把你原来代码里的这三个函数粘贴在这里 ...