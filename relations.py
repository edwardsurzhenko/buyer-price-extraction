"""Rank offers with explicit numerical comparisons between buyer and seller."""

import argparse
import math
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

from joint import MODELS, Ranker, RobertaTokenizerFast, encode_chats, objective
import numpy as np
import torch
from torch import nn

from predict import magnitude
from spans import MASK, PATTERN
from split_data import get_data

SEED = 2581
BS = 40
WIDTH = 192


def seller_values(msgs):
    numbers = []
    for i, m in enumerate(msgs):
        if m["side"]:
            for match in PATTERN.finditer(MASK.sub(" ", m["text"])):
                n = magnitude(SimpleNamespace(num=match["num"], unit=(match["unit"] or "").strip()))
                if n > 0:
                    numbers.append((i, n))
    return numbers


def compare_numbers(n, other):
    # Include abbreviated references such as 18 vs 18000 without forcing an interpretation.
    if not n:
        return [False] * 9
    ratios = [v / n for v in other if v > 0]
    return [
        any(v == 1 for v in ratios),
        any(0.5 <= v < 1 for v in ratios),
        any(1 < v <= 2 for v in ratios),
        any(0.85 <= v < 1 for v in ratios),
        any(1 < v <= 1.15 for v in ratios),
        any(0.95 <= v * 1000 <= 1.05 or 0.95 <= v / 1000 <= 1.05 for v in ratios),
        any(0.5 <= v * 1000 < 0.95 or 0.5 <= v / 1000 < 0.95 for v in ratios),
        any(1.05 < v * 1000 <= 2 or 1.05 < v / 1000 <= 2 for v in ratios),
        bool(ratios),
    ]


def properties(msgs, cs):
    sellers = seller_values(msgs)
    values = [magnitude(c) for c in cs]
    out = []
    for j, c in enumerate(cs):
        n = values[j]
        digits = re.sub(r"\D", "", c.num)
        left = c.left.lower().strip()
        right = c.right.lower().strip()
        unit = c.unit.strip().lower()
        own = values[:j] + values[j + 1 :]
        flags = [
            bool(unit),
            unit.startswith(("ты", "т", "к", "k")),
            unit.startswith(("м", "лям")),
            any(ch in unit for ch in "р₽$€"),
            c.upper,
            c.lower,
            "." in c.num,
            "," in c.num,
            len(digits) == 0,
            len(digits) == 1,
            len(digits) == 2,
            len(digits) == 3,
            len(digits) >= 4,
            digits.endswith("0"),
            digits.endswith("00"),
            digits.endswith("000"),
            0 < n <= 24,
            1900 <= n < 2031,
            n >= 100,
            n >= 1000,
            n >= 100000,
            not left,
            not right,
            right.startswith("?"),
            not left and len(right) < 3,
            bool(re.search(r"\b(?:за|до|по|в|от)$", left)),
            bool(re.match(r"(?:кг|км|кв|метр|час|год|см|штук|шт|дн|чел|минут|%|:|м2|м²)", right)),
            c.count > 1,
            c.pos == 0,
            c.pos == c.count - 1,
            j == 0,
            j == len(cs) - 1,
            n == max(values),
            n == min(values),
            not own,
            c.index == 0,
            c.index == len(msgs) - 1,
            c.index > 0 and msgs[c.index - 1]["side"],
            c.index + 1 < len(msgs) and msgs[c.index + 1]["side"],
        ]
        for vals in (
            values[:j],
            values[j + 1 :],
            [v for i, v in sellers if i < c.index],
            [v for i, v in sellers if i > c.index],
        ):
            flags.extend(compare_numbers(n, vals))
        out.append(flags)
    return out


def prepare(data, tok):
    table = [x for _, msgs, cs in data if cs for x in properties(msgs, cs)]
    chunks = encode_chats(data, tok, width=WIDTH)
    return [(seq, pos, y, k, table[k : k + len(y)]) for seq, pos, y, k, _, _ in chunks]


def batches(chunks, train):
    order = sorted(
        range(len(chunks)), key=lambda k: len(chunks[k][0]) + (random.random() * 24 if train else 0)
    )
    parts = [order[i : i + BS] for i in range(0, len(order), BS)]
    if train:
        random.shuffle(parts)
    for ids in parts:
        width = math.ceil(max(len(chunks[k][0]) for k in ids) / 8) * 8
        n = max(len(chunks[k][1]) for k in ids)
        x = np.zeros((len(ids), width), np.int64)
        pos = np.zeros((len(ids), n), np.int64)
        y = np.full(pos.shape, -1, np.float32)
        f = np.zeros((*pos.shape, len(chunks[0][-1][0])), np.float32)
        ix = []
        for j, k in enumerate(ids):
            seq, loc, labels, offset, attrs = chunks[k]
            x[j, : len(seq)] = seq
            pos[j, : len(loc)] = loc
            y[j, : len(loc)] = labels
            f[j, : len(loc)] = attrs
            ix.extend(range(offset, offset + len(loc)))
        yield ix, [torch.from_numpy(t).cuda() for t in (x, pos, y, f)]


class RelationRanker(nn.Module):
    def __init__(self, name, rev, n):
        super().__init__()
        self.body = Ranker(name, rev).bert
        dim = self.body.config.hidden_size
        self.head = nn.ModuleDict(
            {
                "number": nn.Sequential(
                    nn.Dropout(0.12), nn.Linear(n, 96), nn.GELU(), nn.LayerNorm(96)
                ),
                "text": nn.Sequential(
                    nn.Dropout(0.15), nn.Linear(dim, 96), nn.GELU(), nn.LayerNorm(96)
                ),
                "direct": nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, 1)),
                "interaction": nn.Sequential(
                    nn.Dropout(0.2), nn.Linear(288, 64), nn.GELU(), nn.Linear(64, 1)
                ),
            }
        )

    def forward(self, x, pos, f):
        hidden = self.body(x, attention_mask=x.ne(0).long()).last_hidden_state
        v = hidden[torch.arange(len(x), device=x.device)[:, None], pos]
        a = self.head["number"](f)
        b = self.head["text"](v)
        y = self.head["direct"](v) + self.head["interaction"](torch.cat((a, b, a * b), -1))
        return y.squeeze(-1).float()


@torch.no_grad()
def infer(model, items):
    model.eval()
    out = np.zeros(sum(len(x[1]) for x in items), np.float32)
    for ix, (x, pos, y, f) in batches(items, False):
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(x, pos, f)
        z = z.masked_fill(y < 0, -1e4)
        q = torch.cat((z, torch.zeros_like(z[:, :1])), 1).softmax(1)[:, :-1]
        out[ix] = ((z.sigmoid() + q) / 2)[y >= 0].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def fit(train, dev):
    assert torch.cuda.is_available()
    random.seed(SEED)
    torch.manual_seed(SEED)
    name, rev, lr = MODELS["large"]
    tok = RobertaTokenizerFast.from_pretrained(name, revision=rev)
    a, b = prepare(train, tok), prepare(dev, tok)
    print("relation windows", len(a), len(b), flush=True)
    net = RelationRanker(name, rev, len(a[0][-1][0])).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.body.parameters() if p.requires_grad], "lr": lr},
            {"params": net.head.parameters(), "lr": 4e-4},
        ],
        weight_decay=0.03,
        fused=True,
    )
    total = 2 * math.ceil(len(a) / BS)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / (0.1 * total), (total - t) / (0.9 * total))
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    t0 = time.monotonic()
    for ep in range(2):
        net.train()
        for step, (_, (x, pos, y, f)) in enumerate(batches(a, True)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                z = net(x, pos, f)
            loss = objective(z, y, torch.ones_like(y[:, 0]))
            if not torch.isfinite(loss):
                raise ValueError("Invalid loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step % 100 == 0:
                print(
                    "relations",
                    ep + 1,
                    step,
                    round(loss.item(), 4),
                    round(time.monotonic() - t0),
                    "s",
                    flush=True,
                )
        yield infer(net, b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    train, val, test = get_data(args.data, args.check)
    # Make accidental use of targets from the evaluation split impossible.
    dev = [({"vertical": r["vertical"]}, m, cs) for r, m, cs in val + test]
    preds = np.stack(list(fit(train, dev)))
    dest = ("check" if args.check else "full") + "_relations.npy"
    np.save(dest, preds)
    print("saved", dest, flush=True)
