import anthropic
import csv
import time

from first_100_texts import get_first_100_texts_only

comments = get_first_100_texts_only()

# --- Prompt ---
SYSTEM_PROMPT = """
You are a content moderation classifier.
Classify the following YouTube comment into the HIGHEST applicable severity:

3 = VIOLENT
meaning it is directed at a target with violent content. It can also be 
explicit physical violence or implicit reference of denial or glorification of historical violence.

2 = OFFENSIVE
targeted at individuals or groups including offensive generalization, contempt, dehumanization, indirect
offensive remarks, but not violent.

1 = INAPPROPRIATE
if the comment has no target but contains terms that are obscene or vulgar, but not violent nor offensive.

0 = ACCEPTABLE
if the comments is not directed at anyone and is not any of the above.

Other instructions:
- A “Target” could be a specific person, group, or identity category.
- If multiple categories apply, output the highest severity.
- Consider implied meaning and referencesas well as explicit wording.
- Output exactly one digit: 0, 1, 2, or 3. Do not output anything else."""

# --- Client (automatically reads ANTHROPIC_API_KEY from environment) ---
client = anthropic.Anthropic()

# --- Output file ---
OUTPUT_FILE = "labels_claude_4.csv"

# Write header
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "comment", "label"])

# --- Label and save one by one ---
for i, comment in enumerate(comments):
    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=5,
            temperature=0, # IMPORTANT: set to 0 for deterministic output
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": comment}]
        )
        label = response.content[0].text.strip()

        # Validate it's what we expect
        if label not in ["0", "1", "2", "3"]:
            print(f"[WARNING] Unexpected output for comment {i}: '{label}'")

    except Exception as e:
        label = "ERROR"
        print(f"[ERROR] Comment {i} failed: {e}")

    # Append to CSV immediately
    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([i, comment, label])

    print(f"[{i+1}/{ len(comments)}] Label: {label} | {comment[:60]}")

    # Small delay to avoid rate limits
    time.sleep(0.3)

print(f"\nDone. Results saved to {OUTPUT_FILE}")