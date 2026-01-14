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

def compute_score(solution_str, ground_truth):
    """
    basic reward only judge by result.
    """
    answer = solution_str.split("</think>")[-1]
    print("answer: ", answer)
    print("ground_truth: ", ground_truth)
    if answer in ground_truth or ground_truth in answer:
        print("same! reward it.")
        return 1.0
    return 0.0

