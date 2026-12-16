"""Совместное ранжирование сумм одного диалога. Обучение только на CUDA."""

import argparse
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from torch import nn
from transformers import (
    BertModel,
    BertTokenizerFast,
    RobertaModel,
    RobertaTokenizerFast,
)

from predict import magnitude, predict
from spans import MASK, VERTICALS, score
from split_data import get_data

MODELS = {
    "large": ("ai-forever/ruRoberta-large", "5192d064ca6ac67c14c40e017ce41612e010f05f", 1.6e-5),
    "base": ("ai-forever/ruBert-base", "05f37a2ca9e333fd18f30cd0c96c68d274793c69", 2.5e-5),
}


def contexts(data, tok, extended=False):
    # Маркеры распознаются токенизатором даже рядом с пунктуацией.
    lines = []
    for row, msgs, cs in data:
        if not cs:
            continue
        pieces = []
        for i, m in enumerate(msgs):
            s = MASK.sub(lambda x: " " * len(x[0]), m["text"])
            if tok.mask_token == "<mask>":
                s = re.sub(r" +", " ", s) if m["side"] else s
            for c in reversed(cs):
                if c.index == i:
                    at = len(c.left)
                    if extended:
                        end = at + len(c.price)
                        s = s[:at] + " " + tok.mask_token + " «" + s[at:end] + "» " + s[end:]
                    else:
                        s = s[:at] + " " + tok.mask_token + " " + s[at:]
            if extended and not s.strip():
                continue
            pieces.append(
                ("Продавец: " if m["side"] else "Покупатель: ") + s + " " + tok.sep_token
                if extended
                else ("продавец: " if m["side"] else "покупатель: ") + s
            )
        line = " ".join(pieces)
        lines.append(re.sub(r"\s+", " ", line) if tok.mask_token == "<mask>" else line)
    return iter(tok(lines, add_special_tokens=False, verbose=False)["input_ids"])


def hints(cs, j):
    c = cs[j]
    s = re.sub(r"\D", "", c.num)
    n = magnitude(c)
    return [
        len(s) / 6,
        (len(s) - len(s.rstrip("0"))) / 5,
        float(bool(c.unit)),
        float(c.upper),
        float(c.lower),
        float(0 < n < 25),
        float(1900 < n < 2030),
        float(n >= 1000),
        float(any(n < magnitude(a) <= n * 1.5 for a in cs)),
        float(j > 0),
        float(j == len(cs) - 1),
        float(bool(re.search(r"\bза\s*$", c.left, re.I))),
    ]


def encode_chats(data, tok, width=176, weights=None):
    encoded = []
    texts = contexts(data, tok, extended=weights is not None)
    cats = {
        k: [tok.cls_token_id] + tok.encode(v, add_special_tokens=False) + [tok.sep_token_id]
        for k, v in VERTICALS.items()
    }
    offset = 0
    for row, _, cs in data:
        if not cs:
            continue
        ids = next(texts)
        loc = [i for i, k in enumerate(ids) if k == tok.mask_token_id]
        if len(loc) != len(cs):
            raise ValueError((len(loc), len(cs)))
        prompt = cats[row["vertical"]]
        # Объединяем близкие суммы. Для длинных диалогов центруем окно на группе.
        a = 0
        while a < len(cs):
            b = a + 1
            while b < len(cs) and loc[b] - loc[a] < width - 70:
                b += 1
            start = max(0, min(len(ids) - width, (loc[a] + loc[b - 1] - width) // 2))
            toks = prompt + ids[start : start + width] + [tok.sep_token_id]
            positions = [x - start + len(prompt) for x in loc[a:b]]
            labels = [int(c.price == row.get("target")) for c in cs[a:b]]
            encoded.append(
                (
                    toks,
                    positions,
                    labels,
                    offset + a,
                    [hints(cs, j) for j in range(a, b)],
                    weights[row["vertical"]] if weights else 1.0,
                )
            )
            a = b
        offset += len(cs)
    return encoded


def batches(items, train, bs=48):
    order = sorted(
        range(len(items)), key=lambda k: len(items[k][0]) + (random.random() * 24 if train else 0)
    )
    groups = [order[i : i + bs] for i in range(0, len(order), bs)]
    if train:
        random.shuffle(groups)
    for group in groups:
        w = ((max(len(items[k][0]) for k in group) + 7) // 8) * 8
        n = max(len(items[k][1]) for k in group)
        ids = np.zeros((len(group), w), np.int64)
        pos = np.zeros((len(group), n), np.int64)
        y = np.full(pos.shape, -1, np.float32)
        f = np.zeros((*pos.shape, 12), np.float32)
        indices = []
        scales = np.ones(len(group), np.float32)
        for i, k in enumerate(group):
            tokens, positions, labels, off, extra, scales[i] = items[k]
            size = len(positions)
            ids[i, : len(tokens)] = tokens
            pos[i, :size] = positions
            y[i, :size] = labels
            f[i, :size] = extra
            indices.extend(range(off, off + size))
        yield indices, [torch.from_numpy(v).cuda() for v in (ids, pos, y, f, scales)]


class Ranker(nn.Module):
    def __init__(self, name, rev):
        super().__init__()
        arch = RobertaModel if name == MODELS["large"][0] else BertModel
        self.bert = arch.from_pretrained(
            name, revision=rev, add_pooling_layer=False, attn_implementation="sdpa"
        )
        self.bert.embeddings.requires_grad_(False)
        frozen = {12: 3, 24: 14}[len(self.bert.encoder.layer)]
        for layer in self.bert.encoder.layer[:frozen]:
            layer.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(self.bert.config.hidden_size + 12, 1))

    def forward(self, x, pos, f):
        h = self.bert(x, attention_mask=x.ne(0).long()).last_hidden_state
        v = h[torch.arange(len(x), device=x.device)[:, None], pos]
        return self.head(torch.cat([v, f], dim=-1)).squeeze(-1).float()


def objective(logits, y, scales):
    # Если одна цена повторилась, суммируем вероятности всех правильных позиций.
    z = logits.masked_fill(y < 0, -1e4)
    z = torch.cat([z, torch.zeros_like(z[:, :1])], 1)
    valid = torch.cat([y > 0, (y <= 0).all(dim=1, keepdim=True)], 1)
    rank = ((z.logsumexp(1) - z.masked_fill(~valid, -1e4).logsumexp(1)) * scales).mean()
    ce = nn.functional.binary_cross_entropy_with_logits(logits, y.clamp_min(0), reduction="none")
    return 0.55 * rank + 0.45 * ((ce * (y >= 0)).sum(1) / (y >= 0).sum(1) * scales).mean()


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    result = np.zeros(sum(len(t[1]) for t in data), np.float32)
    for idx, (x, pos, y, f, _) in batches(data, False):
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(x, pos, f)
        z = z.masked_fill(y < 0, -1e4)
        p = torch.cat([z, torch.zeros_like(z[:, :1])], 1).softmax(1)[:, :-1]
        result[idx] = (0.5 * p + 0.5 * z.sigmoid())[y >= 0].cpu().numpy()
    return result


def train_joint(train, dev, family, seed):
    assert torch.cuda.is_available(), "CUDA required"
    torch.manual_seed(seed)
    random.seed(seed)
    extended = family == "extended"
    if extended:
        family = "large"
    model, rev, lr = MODELS[family]
    kind = RobertaTokenizerFast if family == "large" else BertTokenizerFast
    tokenizer = kind.from_pretrained(model, revision=rev)
    assert tokenizer.pad_token_id == 0
    print("Tokenizer", kind.__name__, tokenizer.mask_token_id, flush=True)
    if extended:
        # Общий вес для всех окон категории, без изменения баланса классов внутри неё.
        positives = Counter(r["vertical"] for r, m, c in train if r["target"] != "NONE")
        weights = {
            v: (sum(positives.values()) / (len(positives) * n)) ** 0.5 for v, n in positives.items()
        }
        print("weights", weights, flush=True)
        a = encode_chats(train, tokenizer, width=256, weights=weights)
        b = encode_chats(dev, tokenizer, width=256, weights=weights)
    else:
        a = encode_chats(train, tokenizer)
        b = encode_chats(dev, tokenizer)
    print(f"encoded {len(a)} training and {len(b)} evaluation windows", flush=True)
    net = Ranker(model, rev).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.bert.parameters() if p.requires_grad], "lr": lr},
            {"params": net.head.parameters(), "lr": 5e-4},
        ],
        weight_decay=0.02,
        fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=2048)
    bs = 32 if extended else 48
    total = 2 * ((len(a) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / (0.1 * total), (total - t) / (0.9 * total))
    )
    start = time.monotonic()
    for ep in range(2):
        net.train()
        for step, (_, (x, pos, y, f, scales)) in enumerate(batches(a, True, bs)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = net(x, pos, f)
            loss = objective(z, y, scales)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 75 == 0:
                print(
                    f"epoch {ep + 1} step {step} loss {loss.item():.4f}, {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        yield evaluate(net, b)


def report(val, probs):
    n = sum(len(c) for r, m, c in val)
    ans = list(predict(val, probs[:n]))
    return score([r for r, m, c in val], ans)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--family", choices=["base", "large", "baseline", "extended"], default="base")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    assert torch.cuda.is_available()
    train, val, test = get_data(args.data, args.check)
    print("rows", len(train), len(val), len(test), flush=True)
    if args.family == "baseline":
        from encoder import train_bert
        from trees import train_trees

        tiny = np.mean(list(train_bert(train, val + test, seed=42, device="cuda"))[-2:], 0)
        trees = train_trees(train, val + test)
        preds = [(tiny + trees) / 2]
    else:
        preds = list(train_joint(train, val + test, args.family, args.seed))
    out = ("check_" if args.check else "full_") + args.family + str(args.seed) + ".npy"
    np.save(out, np.stack(preds))
    print(out, report(val, np.mean(preds, axis=0)), flush=True)


if __name__ == "__main__":
    main()
