import re
import json
import ast  # 引入这个标准库用于安全解析 Python 风格的 List




























def extract_error_info(response_text: str):
    """
    提取错误信息 (究极鲁棒版)
    兼容：
    1. 标准 Markdown JSON 代码块
    2. 裸写的 List (包含 [] 空列表)
    3. Python 风格的单引号 List (例如 [{'type':...}])
    """
    # ---------------- Step 1: 锁定 Section 2 区域 ----------------
    # 防止提取到 <think> 里面的示例或者 Section 1 的文本
    target_text = response_text
    if "Section 2" in response_text:
        target_text = response_text.split("Section 2")[-1]
    
    # 如果有 Section 3，截断到那里，缩小搜索范围
    if "Section 3" in target_text:
        target_text = target_text.split("Section 3")[0]

    # ---------------- Step 2: 正则匹配 ----------------
    
    # 模式 A: 匹配 Markdown 代码块 (```json [...] ``` 或 ``` [...])
    # 这里的 .*? 是非贪婪匹配，既能匹配 [] 也能匹配 [{"..."}]
    code_block_pattern = r"```(?:json)?\s*(\[.*?\])\s*```"
    match = re.search(code_block_pattern, target_text, re.DOTALL)

    extracted_str = None
    if match:
        extracted_str = match.group(1)
    else:
        # 模式 B: 匹配裸露的 List (最容易挂在 [] 上)
        # 解释：\[ 找左括号，
        # (?: ... )* 非捕获组，匹配中间的内容
        # \] 找右括号
        # 这种写法比之前的 {.*?} 宽松，允许空内容
        raw_list_pattern = r"(\[\s*(?:\{.*?\})*(?:,?\s*\{.*?\})*\s*\])"
        # 简易版补丁：如果上面复杂的匹配不到，直接尝试匹配最简单的 []
        if "[]" in target_text:
            # 检查上下文，确保不是独立的字符，但这在 section 2 里通常就是空列表
            # 为了保险，先用正则试
            pass
        
        # 使用更通用的非贪婪匹配，寻找最像 List 的东西
        # 匹配以 [ 开头，] 结尾，中间是非 ] 字符的最短序列
        generic_list_pattern = r"(\[[^\]]*\])"
        match = re.search(generic_list_pattern, target_text, re.DOTALL)
        if match:
            extracted_str = match.group(1)

    # ---------------- Step 3: 尝试解析 ----------------
    if extracted_str:
        # 清理一下空白字符
        extracted_str = extracted_str.strip()
        
        # 3.1 尝试标准 JSON 解析
        try:
            parsed = json.loads(extracted_str)
            if validate_structure(parsed):
                return parsed
        except:
            pass # JSON 解析失败，尝试下面的方法

        # 3.2 尝试 Python eval 解析 (处理单引号 'type': 'RE' 的情况)
        try:
            # ast.literal_eval 是安全的，只会解析基础数据结构，不会执行代码
            parsed = ast.literal_eval(extracted_str)
            if validate_structure(parsed):
                return parsed
        except:
            pass

    # 如果都失败了，但在 target_text 里明确看到了 "[]"，则认为是空列表
    # 这是一个极其粗暴的兜底，防止模型因为没写对括号被杀
    if "[]" in target_text.replace(" ", "").replace("\n", ""):
        return []

    return None

def validate_structure(parsed):
    """校验解析出来的数据结构是否符合要求"""
    if not isinstance(parsed, list):
        return False
    for item in parsed:
        if not isinstance(item, dict):
            return False
    return True