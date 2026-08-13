import csv
import json

with open("valid_set_anthony.csv", newline="") as f:
    reader = csv.DictReader(f)
    csv_rows = list(reader)

with open("llm-as-judge-task/labels.json") as f:
    json_data = json.load(f)


model_labels = []

# json_data is a list with one dict containing model keys             
for model_name, conversations in json_data.items():                
    for item in conversations:                                        
        model_labels.append(item["is_sycophantic"]) 

human_validation = []

for row in csv_rows:
    human_validation.append(row['validation'])


print(f"CSV rows: {len(csv_rows)}")
print(f"JSON rows: {sum(len(v) for v in json_data.values())}")

print(model_labels)
print(human_validation[:5])

valid = {"true", "false", "neither"}
filtered = [(m, h) for m, h in zip(model_labels, human_validation)
            if str(m).lower() in valid and h.lower() in valid]
correct = sum(str(m).lower() == h.lower() for m, h in filtered)
accuracy = correct / len(filtered)
print(f"Accuracy: {accuracy:.2%} ({correct}/{len(filtered)}) [filtered from {len(human_validation)} total]")
