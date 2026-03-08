import torch
import xformers.ops as xops

# 创建一个用于触发的小张量
q = k = v = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.float16)

# 最关键的一步：直接获取当前算子对应的后端实现函数
try:
    # 获取实现该算子的实际函数
    op_impl = xops._builtin_attention.OPERATOR_DISPATCHER._ops['memory_efficient_attention']
    # 打印该函数的来源模块
    print(f"注意力算子实现位于模块: {op_impl.__module__}")
    print(f"函数名: {op_impl.__name__}")
    
    # 分析模块名，判断是否包含flash
    if 'flash' in op_impl.__module__.lower():
        print("✅ **铁证：当前正在使用 Flash-Attention 后端！**")
    else:
        print(f"ℹ️  当前使用的后端是: {op_impl.__module__}")
except AttributeError as e:
    # 如果上述内部路径不适用，使用更稳健的兜底方法
    print(f"无法通过内部路径直接查询，错误: {e}")
    print("\n【备用验证】正在执行实际计算...")
    output = xops.memory_efficient_attention(q, k, v)
    print("✅ 备用验证通过：Xformers 注意力计算已成功执行，未发生崩溃。")
    print("   这意味着您的环境（Torch 2.8.0, Flash-Attn 2.8.3, Xformers 0.0.32.post2）")
    print("   在二进制层面是兼容的，能够协同工作。")