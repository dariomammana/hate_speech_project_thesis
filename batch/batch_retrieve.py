import anthropic
import csv
from utils.unique_comments import get_all_unique_comments

client = anthropic.Anthropic()

# --- Load batch ID ---
with open("batch_id.txt", "r") as f:
    batch_id = f.read().strip()

print(f"Checking batch: {batch_id}")

# --- Check status ---
batch = client.beta.messages.batches.retrieve(batch_id)
print(f"Status: {batch.processing_status}")
print(f"Completed: {batch.request_counts.succeeded}")
print(f"Errored:   {batch.request_counts.errored}")

if batch.processing_status != "ended":
    print("Not ready yet — run this script again later.")
else:
    print("Done! Downloading results...")

    # Load comments to recover the text for each index
    comments = get_all_unique_comments()

    # --- Collect results ---
    results = []
    for result in client.beta.messages.batches.results(batch_id):
        i = int(result.custom_id.split("_")[1])
        comment = comments[i]
        if result.result.type == "succeeded":
            label = result.result.message.content[0].text.strip()
        else:
            label = "ERROR"
            print(f"Error on comment_{i}: {result.result.error}")
        results.append((i, comment, label))

    # Sort by original index
    results.sort(key=lambda x: x[0])

    # --- Save to CSV ---
    with open("labels_LLM.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "comment", "label"])
        for i, comment, label in results:
            writer.writerow([i, comment, label])

    # --- Summary ---
    labels = [r[2] for r in results]
    errors = labels.count("ERROR")
    print(f"\nSaved {len(results)} labels to labels_LLM.csv")
    if errors > 0:
        print(f"Warning: {errors} errors — check those rows manually")
    else:
        print("No errors — all comments labeled successfully")
