"""Локальный классификатор по контексту суммы с RuBERT-tiny2."""

import random
import re
import time

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

from spans import VERTICALS

REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MODEL = "cointegrated/rubert-tiny2"


def clean(s):
    return re.sub(r"_+|\s+", " ", s).lower().replace("ё", "е")


def encode(data, tokenizer):
    items, labels = [], []
    for row, messages, spans in data:
        for c in spans:
            v = VERTICALS[row["vertical"]]
            prev = " ".join(
                ("продавец" if m["side"] else "покупатель")
                + ": "
                + re.sub(r"<[^>]+>", "", m["text"])
                for m in messages[max(0, c.index - 2) : c.index]
            )
            reply = " ".join(
                ("продавец" if m["side"] else "покупатель")
                + ": "
                + re.sub(r"<[^>]+>", "", m["text"])
                for m in messages[c.index + 1 : c.index + 3]
            )
            items.extend(
                [
                    v,
                    clean(prev[-140:]),
                    clean(c.left[-160:]),
                    clean(c.price),
                    clean(c.right[:140]),
                    clean(reply[:160]),
                ]
            )
            labels.append(float(row.get("target") == c.price))
    ids = tokenizer(items, add_special_tokens=False, verbose=False)["input_ids"]
    sequences, positions = [], []
    sep = [tokenizer.sep_token_id]
    for v, prev, left, price, right, reply in zip(*[iter(ids)] * 6):
        prefix = [tokenizer.cls_token_id] + v + prev[-17:] + sep + left[-22:]
        positions.append(len(prefix))
        sequences.append(
            prefix + [tokenizer.mask_token_id] + price[:10] + right[:18] + sep + reply[:20] + sep
        )
    return sequences, np.asarray(positions), np.asarray(labels, dtype=np.float32)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.bert = BertModel.from_pretrained(
            model,
            revision=REVISION,
            add_pooling_layer=False,
            use_safetensors=True,
            attn_implementation="eager",
        )
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, ids, pos):
        h = self.bert(ids, attention_mask=ids.ne(0).long()).last_hidden_state
        return self.head(h[torch.arange(len(ids), device=ids.device), pos]).flatten()


def batches(encoded, device, train, size=96):
    seq, pos, labels = encoded
    order = sorted(
        range(len(seq)), key=lambda i: len(seq[i]) + (random.random() * 10 if train else 0)
    )
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if train:
        random.shuffle(groups)
    for idx in groups:
        width = (max(len(seq[i]) for i in idx) + 15) // 16 * 16
        x = np.zeros((len(idx), width), dtype=np.int64)
        for j, i in enumerate(idx):
            x[j, : len(seq[i])] = seq[i]
        yield idx, [torch.from_numpy(a).to(device) for a in (x, pos[idx], labels[idx])]


@torch.no_grad()
def infer(net, data, device):
    net.eval()
    out = np.empty(len(data[0]))
    for idx, (x, pos, _) in batches(data, device, False):
        out[idx] = net(x, pos).sigmoid().cpu().numpy()
    return out


def train_bert(train, dev, model=MODEL, seed=42, epochs=3, device="cpu"):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tok = BertTokenizerFast.from_pretrained(model, revision=REVISION)
    a, b = encode(train, tok), encode(dev, tok)
    net = Encoder(model).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": net.bert.parameters(), "lr": 5e-5},
            {"params": net.head.parameters(), "lr": 8e-4},
        ],
        foreach=False,
    )
    steps = epochs * ((len(a[0]) + 95) // 96)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / (0.08 * steps), (steps - t) / (0.92 * steps))
    )
    start = time.monotonic()
    for ep in range(epochs):
        net.train()
        for step, (_, (x, pos, y)) in enumerate(batches(a, device, True)):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(x, pos), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            if step % 100 == 0:
                print(
                    f"epoch={ep + 1} step={step} loss={loss.item():.4f} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
        yield infer(net, b, device)
