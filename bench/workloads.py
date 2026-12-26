"""Build the three benchmark workloads from public datasets. Same seed, same requests.

sql        text-to-SQL questions, short prompts, short answers that repeat table and column names
assistant  open questions behind one long system prompt that every request shares
chat       open questions with no shared prompt and answers of very different lengths
"""
from __future__ import annotations

import random

SQL_SYSTEM = "You translate questions into SQLite queries. Reply with a single SQL query and nothing else."

ASSISTANT_SYSTEM = """You are the help assistant of an online bicycle shop. Follow this policy.
Returns: unused bicycles and parts can be returned within 30 days of delivery with the order number. Anything that has
been ridden can be returned within 10 days only if it is faulty, after a mechanic has confirmed the fault. Helmets,
inner tubes and custom wheels can't be returned once unpacked. Refunds go to the original payment method within 7
working days; orders paid in store are refunded in store, and the customer must bring the receipt.
Guarantee: frames are covered for 5 years from delivery, electric motors and batteries for 2 years, other parts for 1
year. Crash damage, racing, wear of tyres, chains and brake pads, and repairs by anyone who is not a mechanic are not
covered. For a guarantee claim, collect the frame number, the purchase date, a description of the fault, two photos and
a time slot. A mechanic calls within 24 hours, and the bicycle can be dropped off or collected within 5 working days.
Delivery: orders above 100 ship free; others cost 8. Bicycles arrive 90 percent assembled with the tools needed to
finish, and full assembly can be booked at any partner workshop. If a box arrives damaged, the customer should refuse
it, or send photos within 48 hours. A missing parcel is investigated with the courier within 5 working days before a
replacement is sent.
Sizing: ask for height and inside leg before recommending a frame size, and say that a test ride is the best check.
Style: answer in plain English in at most five sentences. Give the next step first, then the reason. Do not promise a
date, a refund or a replacement that this policy does not guarantee. If the policy does not cover the question, say so
and offer to pass it to a person. If someone reports a cracked frame, brakes that do not hold or a battery that is hot
or swollen, tell them to stop riding at once before anything else. Never ask for a password, a full card number or a
PIN. If the question is not about an order or a bicycle, answer it briefly from general knowledge."""


def build(tokenizer, n: int = 128, seed: int = 0) -> dict[str, list[dict]]:
    """workload -> [{"prompt": token ids, "max_tokens": int}]"""
    from datasets import load_dataset

    rng = random.Random(seed)

    def chat(system: str | None, user: str) -> list[int]:
        messages = [{"role": "system", "content": system}] if system else []
        text = tokenizer.apply_chat_template([*messages, {"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True)
        return tokenizer.encode(text)

    sql = load_dataset("b-mc2/sql-create-context", split="train")
    rows = [sql[i] for i in rng.sample(range(len(sql)), n)]
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    open_ended = [r["instruction"] for r in dolly if not r["context"] and 10 < len(r["instruction"]) < 400]
    asks = rng.sample(open_ended, 2 * n)
    return {
        "sql": [{"prompt": chat(SQL_SYSTEM, f"Schema:\n{r['context']}\n\nQuestion: {r['question']}"),
                 "max_tokens": 96} for r in rows],
        "assistant": [{"prompt": chat(ASSISTANT_SYSTEM, q), "max_tokens": 96} for q in asks[:n]],
        "chat": [{"prompt": chat(None, q), "max_tokens": 256} for q in asks[n:]],
    }
