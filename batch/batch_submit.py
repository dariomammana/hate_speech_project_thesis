import anthropic
from utils.unique_comments import get_all_unique_comments

# --- Load comments ---
comments = get_all_unique_comments()
print(f"Total unique comments to label: {len(comments)}")

# --- Your prompt ---
SYSTEM_PROMPT = """You are a content moderation classifier.
Label the following YouTube comment with exactly one digit according to these instructions:

3, VIOLENT, meaning it is directed at a target with violent content. it can also be 
explicit physical violence or implicit reference of denial or glorification of historical violence.
2, OFFENSIVE, targeted at individuals or groups including offensive generalization, contempt, dehumanization, indirect
offensive remarks, but not violent.
1, INAPPROPRIATE, if the comment has no target but contains terms that are obscene or vulgar, but not violent nor offensive.
0, APPROPRIATE, if the comments is not directed at anyone and is not any of the above.

Respond with ONLY a single digit: 0, 1, 2, or 3. Nothing else."""

# --- Client ---
client = anthropic.Anthropic()

# --- Build batch requests ---
requests = []
for i, comment in enumerate(comments):
    requests.append(
        anthropic.types.message_create_params.MessageCreateParamsNonStreaming(
            custom_id=f"comment_{i}",
            params={
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 5,
                "temperature": 0,
                "system": [
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"}
                    }
                ],
                "messages": [
                    {"role": "user", "content": comment}
                ]
            }
        )
    )

# --- Submit ---
print("Submitting batch...")
batch = client.beta.messages.batches.create(requests=requests)

with open("batch_id.txt", "w") as f:
    f.write(batch.id)

print("Batch submitted successfully.)
print(f"ID: {batch.id} (saved to batch_id.txt)")
print(f"Status: {batch.processing_status}")
print("Run batch_retrieve.py to check status and download results when ready.")
