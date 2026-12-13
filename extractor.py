import collections
import csv
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
WIDTH = 12
LIMIT = 384
OVERLAP = 80


@dataclass
class Window:
    row: int
    start: int
    end: int


@dataclass
class Chat:
    chat_id: str
    vertical: str
    texts: list[str]
    buyers: list[bool]
    target: str
    ids: list[int]
    owners: list[int]
    offsets: list[tuple[int, int]]


def load_data(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file))
    chats = []
    for row in records:
        messages = json.loads(row["payload"])
        chats.append(
            Chat(
                chat_id=row["chat_id"],
                vertical=row["vertical"],
                texts=[message["text"] or "" for message in messages],
                buyers=[message["side"] is False for message in messages],
                target=row.get("target", NONE),
                ids=[],
                owners=[],
                offsets=[],
            )
        )
    return chats


def encode(chats: list[Chat], tokenizer):
    """owners хранит номер реплики покупателя. Ноль исключает токен из ответа."""
    role_ids = tokenizer.convert_tokens_to_ids(["[BUYER]", "[SELLER]"])
    for begin in range(0, len(chats), 400):
        group = chats[begin : begin + 400]
        tokens = tokenizer(
            [text for chat in group for text in chat.texts],
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        pairs = iter(zip(tokens["input_ids"], tokens["offset_mapping"]))
        for chat in group:
            for index, buyer in enumerate(chat.buyers):
                ids, offsets = next(pairs)
                role = role_ids[0 if buyer else 1]
                chat.ids.extend([role, *ids])
                chat.owners.extend([0, *([index + 1 if buyer else 0] * len(ids))])
                chat.offsets.extend([(0, 0), *offsets])


def make_windows(chats):
    windows = []
    size = LIMIT - 3  # CLS, категория и SEP
    for row, chat in enumerate(chats):
        begin = 0
        while True:
            end = min(begin + size, len(chat.ids))
            windows.append(Window(row, begin, end))
            if end == len(chat.ids):
                break
            begin = end - OVERLAP
    return windows


def batches(windows, batch_size):
    ordered = sorted(windows, key=lambda window: window.end - window.start)
    for begin in range(0, len(ordered), batch_size):
        yield ordered[begin : begin + batch_size]


def pack(group, chats, tokenizer, device):
    length = max(window.end - window.start + 3 for window in group)
    length = (length + 7) // 8 * 8
    ids = np.full((len(group), length), tokenizer.pad_token_id, dtype=np.int64)
    owners = np.zeros_like(ids)
    vertical_ids = tokenizer.convert_tokens_to_ids([f"[{value}]" for value in VERTICALS])
    for index, window in enumerate(group):
        chat = chats[window.row]
        count = window.end - window.start
        ids[index, : count + 3] = [
            tokenizer.cls_token_id,
            vertical_ids[VERTICALS.index(chat.vertical)],
            *chat.ids[window.start : window.end],
            tokenizer.sep_token_id,
        ]
        owners[index, 2 : count + 2] = chat.owners[window.start : window.end]
    return torch.from_numpy(ids).to(device), torch.from_numpy(owners).to(device)


class Extractor(nn.Module):
    """Сравниваем фрагменты длиной до WIDTH токенов внутри одной реплики с NONE."""

    def __init__(self, backbone, vocab_size, pad_id):
        super().__init__()
        self.encoder = AutoModel.from_config(
            AutoConfig.from_pretrained(backbone), add_pooling_layer=False
        )
        self.encoder.resize_token_embeddings(vocab_size, mean_resizing=False)
        self.dropout = nn.Dropout(0.1)
        self.boundaries = nn.Linear(self.encoder.config.hidden_size, 2)
        self.no_price = nn.Linear(self.encoder.config.hidden_size, 1)
        self.width_bias = nn.Parameter(torch.zeros(WIDTH))
        self.pad_id = pad_id

    def forward(self, ids, owners):
        sequence = self.encoder(ids, attention_mask=ids.ne(self.pad_id)).last_hidden_state
        sequence = self.dropout(sequence)
        boundaries = self.boundaries(sequence).float()
        position = torch.arange(ids.size(1), device=ids.device)
        end = position[:, None] + torch.arange(WIDTH, device=ids.device)
        in_bounds = end < ids.size(1)
        end = end.clamp(max=ids.size(1) - 1)
        valid = owners.unsqueeze(-1).eq(owners[:, end]) & owners.unsqueeze(-1).gt(0) & in_bounds
        spans = boundaries[:, :, 0, None] + boundaries[:, end, 1] + self.width_bias
        spans = spans.masked_fill(~valid, -1e4)
        return torch.cat((spans.flatten(1), self.no_price(sequence[:, 0]).float()), dim=1)


def predict(model, chats, windows, tokenizer, device, batch_size):
    model.eval()
    candidates = [collections.defaultdict(list) for _ in chats]
    with torch.inference_mode():
        for group in batches(windows, batch_size):
            ids, owners = pack(group, chats, tokenizer, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, owners)
            values, indices = logits[:, :-1].topk(20, dim=1)
            margin = (values - logits[:, -1:]).cpu().numpy()
            log_confidence = (values - logits.logsumexp(1, keepdim=True)).cpu().numpy()
            indices = indices.cpu().numpy()
            for row, window in enumerate(group):
                chat = chats[window.row]
                for score, logp, index in zip(margin[row], log_confidence[row], indices[row]):
                    if score < -100:
                        break
                    start, width = divmod(int(index), WIDTH)
                    first = start + window.start - 2
                    last = first + width
                    owner = chat.owners[first]
                    text = chat.texts[owner - 1][chat.offsets[first][0] : chat.offsets[last][1]]
                    if text and text != NONE:
                        candidates[window.row][text].append((float(score), float(logp)))
    return [
        {
            text: (max(score for score, _ in scores), max(logp for _, logp in scores))
            for text, scores in by_text.items()
        }
        for by_text in candidates
    ]


def metrics(chats, predictions):
    totals = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for chat, prediction in zip(chats, predictions):
        values = totals[chat.vertical]
        values[0] += int(prediction != NONE and prediction == chat.target)
        values[1] += int(prediction != NONE)
        values[2] += int(chat.target != NONE)
    f1 = {
        vertical: 2 * correct / max(1, predicted + target)
        for vertical, (correct, predicted, target) in totals.items()
    }
    return sum(f1.values()) / len(f1), f1, totals


def write_output(path, chats: list[Chat], predictions: list[str]):
    if len(chats) != len(predictions):
        raise ValueError("Число ответов не совпадает с числом чатов")
    expected_ids = [chat.chat_id for chat in chats]
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Повторяющийся chat_id")
    for chat, prediction in zip(chats, predictions):
        if not prediction or not (
            prediction == NONE
            or any(prediction in text for text, buyer in zip(chat.texts, chat.buyers) if buyer)
        ):
            raise ValueError(f"Недопустимый ответ для {chat.chat_id}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(zip(expected_ids, predictions))
    with temporary.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        assert next(reader) == ["chat_id", "target_price"]
        assert list(reader) == [list(pair) for pair in zip(expected_ids, predictions)]
    temporary.replace(path)


def extract(chats, backbone, weights):
    from safetensors.torch import load_file

    tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=True)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["[BUYER]", "[SELLER]", *[f"[{v}]" for v in VERTICALS]]}
    )
    encode(chats, tokenizer)
    windows = make_windows(chats)
    device = torch.device("cuda")
    model = Extractor(backbone, len(tokenizer), tokenizer.pad_token_id).to(device)
    outputs = []
    for path in weights:
        model.load_state_dict(load_file(path))
        outputs.append(predict(model, chats, windows, tokenizer, device, 48))
    return outputs
