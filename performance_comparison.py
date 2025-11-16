#!/usr/bin/env python3
"""
GPU vs CPU 性能对比总结
基于 Qwen2.5-Coder-3B-Instruct 模型测试结果
"""

print("🔥 GPU vs CPU 性能对比总结")
print("=" * 50)

print("\n📊 时间性能对比:")
print("-" * 30)
print("GPU (MPS) 版本:")
print(f"  总时间:     43.57秒")
print(f"  模型加载:   5.33秒 (12.2%)")
print(f"  推理时间:   36.65秒 (84.1%)")
print(f"  生成速度:   5.5 tokens/秒")

print("\nCPU 版本:")
print(f"  总时间:     50.07秒")
print(f"  模型加载:   16.51秒 (33.0%)")
print(f"  推理时间:   30.96秒 (61.8%)")
print(f"  生成速度:   6.5 tokens/秒")

print("\n🚀 性能分析:")
print("-" * 30)
print("✅ GPU 优势:")
print(f"  • 模型加载快: 5.33秒 vs 16.51秒 (快3.1倍)")
print(f"  • 内存效率高: 约6GB vs 12GB (节省50%内存)")
print(f"  • GPU加速: 充分利用60核心MPS")
print(f"  • 总体性能: 快15% (43.57秒 vs 50.07秒)")

print("\n⚡ CPU 优势:")
print(f"  • 推理速度: 30.96秒 vs 36.65秒 (快18%)")
print(f"  • tokens/秒: 6.5 vs 5.5 (快18%)")
print(f"  • 兼容性好: 无GPU内存限制")
print(f"  • 内存精度: float32 vs float16")

print("\n💾 内存使用对比:")
print("-" * 30)
print(f"GPU (MPS):")
print(f"  • 估算内存: ~6GB")
print(f"  • 数据类型: float16")
print(f"  • 统一内存: CPU+GPU共享")

print(f"\nCPU:")
print(f"  • RSS内存: 12.02 GB")
print(f"  • VMS内存: 49.59 GB")
print(f"  • 数据类型: float32")

print("\n🎯 推荐配置:")
print("-" * 30)
print("• 日常使用: GPU版本 (启动快, 内存省)")
print("• 精度要求: CPU版本 (float32精度)")
print("• 长时间运行: GPU版本 (内存效率高)")
print("• 复杂推理: GPU版本 (并行计算优势)")

print("\n📝 关键发现:")
print("-" * 30)
print("1. M2 Ultra的MPS后端表现优秀")
print("2. GPU在模型加载阶段优势明显")
print("3. CPU在单次推理速度上略有优势")
print("4. GPU内存效率是关键优势")
print("5. 两版本生成质量完全一致")

print("\n🏆 最终结论:")
print("=" * 30)
print("🥇 推荐使用 GPU (MPS) 版本")
print("• 综合性能更优")
print("• 内存使用更高效")
print("• 适合长时间使用")
print("• 充分发挥M2 Ultra硬件优势")