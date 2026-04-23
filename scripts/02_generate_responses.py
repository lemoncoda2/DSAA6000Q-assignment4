import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

with open("outputs/sampled_instructions.json", "r", encoding="utf-8") as f:
    data = json.load(f)

model_name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
)

results = []
for idx, item in enumerate(data):
    print(f"[{idx+1}/{len(data)}] Generating responses...")
    messages = [{"role": "user", "content": item["instruction"]}]

    responses = []
    for _ in range(5):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.8, top_p=0.9)
        generated = output_ids[0, inputs["input_ids"].shape[1]:]
        responses.append(tokenizer.decode(generated, skip_special_tokens=True))

    results.append({"id": item["id"], "instruction": item["instruction"], "responses": responses})

with open("outputs/generated_responses.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"Done. {len(results)} instructions, 5 responses each.")
