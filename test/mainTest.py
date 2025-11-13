from medical_qa_system_v1 import MedicalNER

def test_postprocess():
    """测试实体后处理"""
    test_cases = [
        # 字典格式
        {'DIS': [], 'SYM': ['胸痛']},
        {'DIS': ['感冒'], 'SYM': ['头痛', '发烧']},
        {'DISEASE': ['糖尿病'], 'SYMPTOM': ['多尿']},

        # 列表格式
        ['DIS:感冒', 'SYM:头痛'],
        ['疾病:高血压', '症状:头晕'],

        # 混合格式
        ['感冒', '头痛'],
    ]

    ner = MedicalNER()
    for i, case in enumerate(test_cases):
        print(f"\n测试 {i + 1}: {case}")
        result = ner._postprocess(case)
        print(f"结果: {result}")


# 在 main() 函数中调用测试
if __name__ == "__main__":
    test_postprocess()
    # main()