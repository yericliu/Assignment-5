import json
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from app import CHECKPOINT, load_base, prompt_ids

URL = ("https://datasets-server.huggingface.co/rows?dataset=berkeley-nest%2FNectar"
       "&config=default&split=train&offset=0&length=80")


def nectar_rows():
    with urllib.request.urlopen(URL, timeout=120) as response:
        rows = json.load(response)["rows"]
    pairs = []
    for item in rows:
        row = item["row"]
        if row["turns"] != 1 or not row["answers"]:
            continue
        question = row["prompt"].strip().removeprefix("Human:").removesuffix("Assistant:").strip()
        answer = min(row["answers"], key=lambda a: a["rank"])["answer"].strip()
        if question and answer:
            pairs.append((question, answer))
    return pairs


def qa_batch(rows, tokenizer):
    inputs, labels = [], []
    for question, answer in rows:
        prefix = prompt_ids(tokenizer, question)[:64]
        target = tokenizer.encode(" " + answer)[:48] + [tokenizer.eos_token_id]
        inputs.append(torch.tensor(prefix + target))
        labels.append(torch.tensor([-100] * len(prefix) + target))
    pad = torch.nn.utils.rnn.pad_sequence
    return (pad(inputs, batch_first=True, padding_value=tokenizer.eos_token_id),
            pad(labels, batch_first=True, padding_value=-100))


def fit_qa(model, tokenizer, pairs):
    norm = model.transformer.ln_f
    norm.requires_grad_(True)
    optimizer = torch.optim.AdamW(norm.parameters(), lr=0.003)
    batches = DataLoader(pairs, batch_size=4, shuffle=True,
                         collate_fn=lambda rows: qa_batch(rows, tokenizer))
    for ids, labels in batches:
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    norm.requires_grad_(False)


@torch.no_grad()
def first_logits(model, tokenizer, pairs):
    return torch.stack([model(torch.tensor([prompt_ids(tokenizer, q)]),
                              use_cache=False).logits[0, -1] for q, _ in pairs])


def fit_format(logits, marker):
    # Only the opening token affects the format reward. Later tokens keep the QA policy.
    bias = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([bias], lr=0.25)
    for step in range(180):
        sample = logits[torch.randint(len(logits), (32,))].clone()
        sample[:, marker] += bias
        policy = torch.distributions.Categorical(logits=sample)
        # Explore the rare marker, correcting for the sampling distribution.
        proposal = policy.probs.detach().clone() * 0.5
        proposal[:, marker] += 0.5
        actions = torch.multinomial(proposal, 1).squeeze(1)
        rewards = (actions == marker).float()
        logp = policy.log_prob(actions)
        q = proposal.gather(1, actions[:, None]).squeeze(1)
        importance = logp.detach().exp() / q
        loss = -(importance * rewards * logp).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return bias.item()


def main():
    torch.manual_seed(17)
    torch.set_num_threads(3)
    model, tokenizer = load_base()
    pairs = nectar_rows()
    train, test = pairs[:-8], pairs[-8:]
    fit_qa(model, tokenizer, train)
    marker, = tokenizer.encode(" •")
    train_logits = first_logits(model, tokenizer, train)
    bias = fit_format(train_logits, marker)
    test_logits = first_logits(model, tokenizer, test)
    print(f"Nectar questions: {len(train)} training, {len(test)} held out")
    for stage, value in [("QA", 0.0), ("RL", bias)]:
        scores = test_logits.clone()
        scores[:, marker] += value
        hits = int((scores.argmax(1) == marker).sum())
        print(f"{stage}: {hits}/{len(test)} greedy replies start with a bullet")
    saved = {"qa_norm": {k: v.tolist() for k, v in model.transformer.ln_f.state_dict().items()},
             "bullet_bias": bias}
    CHECKPOINT.write_text(json.dumps(saved, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
