from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
save_directory = "./models/models--Qwen--Qwen2.5-0.5B-Instruct"

# 下载并保存 tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.save_pretrained(save_directory)

# 下载并保存模型
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
model.save_pretrained(save_directory, safe_serialization=True)  # 保存为 .safetensors 格式
