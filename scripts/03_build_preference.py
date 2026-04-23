import json
import llm_blender
from datasets import Dataset

with open("outputs/generated_responses.json", "r", encoding="utf-8") as f:
    data = json.load(f)
print(f"Loaded {len(data)} instructions, each with {len(data[0]['responses'])} responses")

blender = llm_blender.Blender()
blender.loadranker("llm-blender/PairRM")

instructions = [item["instruction"] for item in data]
candidates = [item["responses"] for item in data]
ranks = blender.rank(instructions, candidates, return_scores=False, batch_size=2)

preference_data = []
for i, item in enumerate(data):
    best_idx = int(ranks[i].argmin())
    worst_idx = int(ranks[i].argmax())
    preference_data.append({
        "instruction": item["instruction"],
        "chosen": item["responses"][best_idx],
        "rejected": item["responses"][worst_idx],
    })

with open("outputs/preference_dataset.json", "w", encoding="utf-8") as f:
    json.dump(preference_data, f, indent=2, ensure_ascii=False)
print(f"Saved {len(preference_data)} preference pairs")

# Push to HuggingFace Hub
hf_repo = "lemoncoda/dsaa6000q" 
ds = Dataset.from_list(preference_data)
ds.push_to_hub(hf_repo)
print(f"Pushed to https://huggingface.co/datasets/{hf_repo}")
