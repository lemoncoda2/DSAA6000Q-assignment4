import json
import random
from datasets import load_dataset

ds = load_dataset("GAIR/lima", split="train", trust_remote_code=True)
instructions = [ex["conversations"][0] for ex in ds]
print(f"Total: {len(instructions)} instructions")

random.seed(42)
sampled = random.sample(instructions, 50)
print(f"Sampled: {len(sampled)}")

output = [{"id": i, "instruction": inst} for i, inst in enumerate(sampled)]
with open("outputs/sampled_instructions.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)
