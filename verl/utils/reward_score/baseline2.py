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

def compute_score(solution_str, ground_truth, extra_info):
    """
    综合打分函数
    Args:
        solution_str: 模型生成的完整字符串
        ground_truth: 期望的最终结论，例如 "\nResult: Passed"
        extra_info: 包含 detailed error info 的字典
    """
    # 1. 切分思考过程，只关注最后的回答部分
    # 如果没有 </think>，则使用全部文本
    answer_content = solution_str.split("</think>")[-1]
    
    # print(f"Processing Answer: {answer_content[:50]}...") # Debug用

    # ================= 核心反作弊逻辑 =================
    # 问题：模型可能输出 "Result: Failed ... Result: Passed" 来混淆视听
    # 解决：正则提取所有出现的结论，并以【最后一个】为准
    
    # 匹配 Result: Passed 或 Result: Failed，忽略大小写和中间空格
    pattern = r"Result:\s*(Passed|Failed)"
    matches = re.findall(pattern, answer_content, re.IGNORECASE)
    
    base_score = 0.0
    
    if not matches:
        # 没找到格式化的结论，直接判定格式错误，0分
        print("Verdict not found.")
        base_score = 0.0
    else:
        # 取最后一个匹配项作为模型的最终决定
        final_verdict = matches[-1].strip() # 得到 "Passed" 或 "Failed"
        
        # 处理 Ground Truth (去掉换行符等噪音)
        clean_gt = ground_truth.strip().replace("Result:", "").strip()
        
        # 严格比对
        if final_verdict.lower() == clean_gt.lower():
            print(f"Verdict Match! ({final_verdict})")
            base_score = 1.0
        else:
            print(f"Verdict Mismatch. Pred: {final_verdict}, GT: {clean_gt}")
            base_score = 0.0

    # ================= 分析一致性逻辑 =================
    # 只有当 Base Score > 0 (结果判对了) 才去计算分析分？
    # 或者不管结果对不对，只要分析对了就给分？
    # 这里假设是叠加分：即使 Verdict 错了，如果能正确指出某些 Runtime Error 也是有价值的
    
    analysis_score = error_type_consistant_score(answer_content, extra_info)
    
    total_score = base_score + analysis_score
    print(f"Base: {base_score}, Analysis: {analysis_score}, Total: {total_score}")
    
    return total_score


def format_score(solution_str):
    pass

def error_type_consistant_score(solution_str, extra_info):
    """
    评分逻辑：
    1. 必须完全准确：模型预测出的每一个错误都必须在 Ground Truth 中存在。
       如果预测了一个不存在的错误（False Positive），直接 0 分。
    2. 召回奖励：在没有误判的前提下，预测出的正确错误越多，分数越高。
    
    solution_str: 模型生成的完整回复
    extra_info: 数据集中的 extra_info 字典，包含 "error_types"
    """
    
    # 1. 提取模型预测的错误列表
    # (假设 extract_error_info 函数已经在上下文中定义)
    pred_error_types = extract_error_info(solution_str)
    
    # 2. 获取标准答案 (Ground Truth)
    # 注意兼容性：根据你的描述，extra_info 可能直接包含 key，也可能嵌套
    gt_error_types = extra_info.get("error_types", [])

    # ---------------- 辅助函数：标准化错误对象用于比较 ----------------
    def normalize_error(err):
        """将错误对象转换为可哈希的 tuple，方便比较和去重"""
        e_type = err.get("type", "")
        e_line = err.get("line")
        
        # 针对 Runtime Error 统一处理行号：
        # 1. 如果是 None，保持 None
        # 2. 如果有值，统一转为字符串，避免 int 52 != str "52"
        if e_line is not None:
            e_line = str(e_line)
        else:
            e_line = "None"
            
        # 如果不是 Runtime Error/Compilation Error，行号通常不重要，可以强制忽略
        if e_type not in ["Runtime Error", "Compilation Error"]:
            e_line = "None"
            
        return (e_type, e_line)

    # ---------------- 核心逻辑 ----------------
    
    # 将 GT 转换为集合，方便快速查找 O(1)
    gt_set = set(normalize_error(gt) for gt in gt_error_types)
    
    # 将 预测结果 也转换为集合（自动去重，避免模型重复输出同一个错误来刷分）
    pred_set = set(normalize_error(pred) for pred in pred_error_types)
    
    print(gt_set, pred_set)

    # 检查 1：是否有误判 (False Positive)
    # 遍历每一个预测结果，如果它不在标准答案里，说明模型“胡说八道”，直接 0 分
    for p_err in pred_set:
        if p_err not in gt_set:
            return 0

    # 检查 2：计算得分 (True Positive)
    # 此时已经保证了 pred_set 中的所有元素都是正确的
    match_count = len(pred_set)

    if match_count == 0:
        return 0

    # 计分方式：
    # 方式 A (线性)：对一个得1分，对两个得2分
    score = match_count
    
    # 方式 B (累加激励)："对的越多加分越多" (1个=1分, 2个=3分, 3个=6分...)
    # score = sum(range(1, match_count + 1)) 

    return score


import re
import json

def extract_error_info(response_text: str) -> list:
    """
    从模型输出文本中提取 Section 2 的 JSON 错误列表。
    
    Args:
        response_text (str): 模型的完整输出文本。
        
    Returns:
        list: 解析后的错误列表。如果解析失败或未找到，返回空列表 []。
    """
    
    # 1. 预处理：定位到 "Section 2" 附近，缩小搜索范围（可选，但推荐，防误配）
    # 这一步是为了防止 Section 1 或 3 里意外出现类似 JSON 的结构
    section_match = re.search(r"(Section 2|Error Prediction).*?(Section 3|Verdict|$)", response_text, re.DOTALL | re.IGNORECASE)
    search_text = section_match.group(0) if section_match else response_text

    # 2. 策略 A：尝试匹配 Markdown 代码块 (```json ... ```)
    # re.DOTALL 让 . 可以匹配换行符
    code_block_pattern = r"```(?:json)?\s*(\[.*?\])\s*```"
    match = re.search(code_block_pattern, search_text, re.DOTALL)

    json_str = None
    if match:
        json_str = match.group(1)
    else:
        # 3. 策略 B：如果没有代码块，尝试直接寻找最外层的方括号 [...]
        # 这种非贪婪匹配能找到第一个看起来像 JSON 数组的字符串
        raw_list_pattern = r"(\[\s*{.*?}\s*\])"
        match = re.search(raw_list_pattern, search_text, re.DOTALL)
        if match:
            json_str = match.group(1)

    # 4. 解析 JSON
    if json_str:
        try:
            # 有时候模型会在 JSON 里加注释 //，标准 json 库不支持，简单的清洗一下
            # (这里只处理最简单的双斜杠注释，复杂的建议用 json5 库)
            # json_str = re.sub(r"//.*", "", json_str) 
            
            error_list = json.loads(json_str)
            
            # 确保解析出来的是个列表
            if isinstance(error_list, list):
                return error_list
            else:
                print(f"[Warn] Extracted JSON is not a list: {type(error_list)}")
                return []
                
        except json.JSONDecodeError as e:
            print(f"[Error] JSON parsing failed: {e}")
            # print(f"Raw string was: {json_str}") # Debug用
            return []
    
    return []


