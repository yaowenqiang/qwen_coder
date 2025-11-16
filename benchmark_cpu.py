import torch
import time
from modelscope import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-Coder-3B-Instruct"

print("🚀 开始加载模型 (CPU版本)...")
start_time = time.time()

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
load_time = time.time()
print(f"✅ Tokenizer加载完成: {load_time - start_time:.2f}秒")

# CPU版本配置
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,  # CPU使用float32
    device_map="cpu",          # 强制使用CPU
    trust_remote_code=True,
    low_cpu_mem_usage=True     # 优化CPU内存使用
)
model_load_time = time.time()
print(f"✅ 模型加载完成 (CPU): {model_load_time - load_time:.2f}秒")

# prepare the model input
prompt = "写一下快速排序算法"
messages = [
    {"role": "user", "content": prompt}
]

print("🔄 开始文本处理...")
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to("cpu")  # 确保输入在CPU
preprocess_time = time.time()
print(f"✅ 文本预处理完成: {preprocess_time - model_load_time:.2f}秒")

# conduct text completion
print("🧠 开始推理 (CPU)...")
with torch.no_grad():
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=200,  # 与GPU版本保持一致
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )
inference_time = time.time()
print(f"✅ 推理完成 (CPU): {inference_time - preprocess_time:.2f}秒")

output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
content = tokenizer.decode(output_ids, skip_special_tokens=True)

decode_time = time.time()
print(f"✅ 解码完成: {decode_time - inference_time:.2f}秒")

print(f"\n📊 CPU性能统计:")
print(f"   总时间: {decode_time - start_time:.2f}秒")
print(f"   模型加载: {model_load_time - load_time:.2f}秒 ({(model_load_time - load_time)/(decode_time - start_time)*100:.1f}%)")
print(f"   推理时间: {inference_time - preprocess_time:.2f}秒 ({(inference_time - preprocess_time)/(decode_time - start_time)*100:.1f}%)")
print(f"   生成速度: {len(output_ids)/(inference_time - preprocess_time):.1f} tokens/秒")

print(f"\n📝 生成内容:")
print(content[:500] + "..." if len(content) > 500 else content)

# 内存使用情况
import psutil
import os
process = psutil.Process(os.getpid())
memory_info = process.memory_info()
print(f"\n💾 内存使用:")
print(f"   RSS内存: {memory_info.rss/1024/1024/1024:.2f} GB")
print(f"   VMS内存: {memory_info.vms/1024/1024/1024:.2f} GB")