# METHOD CODE, FOR READING. It needs the article texts, which are not in this repository, so the
# training does not run here. See method/README.md. Changes from the original are listed there.
"""Turn every article into vectors with a frozen encoder (needs a GPU; about 1 minute per encoder).

    python -m transformer.embeddings december    XLM-R-large, the [CLS] vector of two texts:
                                                 "thesis" (thesis design) and "plain" (corrected)
    python -m transformer.embeddings new         four encoders, three ways of pooling, masked text
    ... --limit 8 --encoder NAME                 a few articles, to check the code on a CPU

"new" needs build/transformer/data.json (python -m transformer.experiment_data).
Writes build/transformer/embeddings/*.npy, one row per row of loso_full.csv.
No labels and no folds are used here, so embeddings can be computed once for all folds.
"""
import argparse
import hashlib
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from transformer.experiment_data import WORK, load, plain_text, thesis_text
from transformer.folds import load_corpus

OUT = WORK / "embeddings"
XLMR = "FacebookAI/xlm-roberta-large"
XLMR_REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"
# encoder: (Hugging Face revision, text its authors ask for in front of a passage)
ENCODERS = {
    XLMR: (XLMR_REVISION, ""),
    "intfloat/multilingual-e5-large": ("3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", "passage: "),
    "BAAI/bge-m3": ("5617a9f61b028005a4858fdac845db406aefb181", ""),
    "jhu-clsp/mmBERT-base": ("c5955035435e2bf121cde7f3c8863ef52ff35d82", ""),
}
# SHA-256 of the December files, made on an RTX 4090. Another GPU gives nearly equal, not identical, numbers.
DECEMBER_SHA256 = {
    "december_thesis": "3f0072affef040eb88f3c9802b1a8484117294a1b6fbf97b35e5d83f89c23be8",
    "december_plain": "7ba23b5e8c526d640b6b71ac49ff2872f8627b70d92617bf1055f4004ba087b9",
}
TITLE_TOKENS, BODY_TOKENS, MAX_TOKENS = 32, 380, 512
BATCH = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- December: the input format of the thesis ----------
def thesis_tokens(tokenizer, title: str, body: str) -> list[int]:
    """[CLS] title [SEP][SEP] body [SEP], title cut at 32 and body at 380 tokens."""
    t = tokenizer(title, add_special_tokens=False)["input_ids"][:TITLE_TOKENS]
    b = tokenizer(body, add_special_tokens=False)["input_ids"][:min(MAX_TOKENS - 4 - len(t), BODY_TOKENS)]
    return [tokenizer.cls_token_id] + t + [tokenizer.sep_token_id] * 2 + b + [tokenizer.sep_token_id]


def december(titles, bodies, thesis_design: bool, model=XLMR, revision=XLMR_REVISION) -> np.ndarray:
    """[CLS] vectors in float32. The thesis design adds [MEDIA] as a new token with a random vector."""
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    encoder = AutoModel.from_pretrained(model, revision=revision, dtype=torch.float32)
    if thesis_design:
        torch.manual_seed(42)
        tokenizer.add_special_tokens({"additional_special_tokens": ["[MEDIA]"]})
        encoder.resize_token_embeddings(len(tokenizer))
    encoder = encoder.to(DEVICE).eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False

    ids = [thesis_tokens(tokenizer, t, b) for t, b in zip(titles, bodies)]
    longest_first = np.argsort([len(i) for i in ids])[::-1]
    vectors = np.zeros((len(ids), encoder.config.hidden_size), np.float32)
    with torch.inference_mode():
        for s in range(0, len(ids), BATCH):
            rows = longest_first[s:s + BATCH]
            length = max(len(ids[i]) for i in rows)
            tokens = torch.full((len(rows), length), tokenizer.pad_token_id)
            attention = torch.zeros((len(rows), length), dtype=torch.long)
            for k, i in enumerate(rows):
                tokens[k, :len(ids[i])] = torch.tensor(ids[i])
                attention[k, :len(ids[i])] = 1
            hidden = encoder(input_ids=tokens.to(DEVICE), attention_mask=attention.to(DEVICE)).last_hidden_state
            vectors[rows] = hidden[:, 0].float().cpu().numpy()
    return vectors


# ---------- new experiments ----------
def pooled(texts: list[str], model: str, revision: str | None, prefix: str) -> dict[str, np.ndarray]:
    """Three vectors per article: 'cls' (first token), 'mean' (all tokens) and 'mid' (mean of three middle layers)."""
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    encoder = AutoModel.from_pretrained(model, revision=revision, dtype=torch.float32).to(DEVICE).eval()
    longest_first = np.argsort([-len(t) for t in texts])
    vectors = None
    with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        for s in range(0, len(texts), BATCH):
            rows = longest_first[s:s + BATCH]
            batch = tokenizer([prefix + texts[i] for i in rows], padding=True, truncation=True,
                              max_length=MAX_TOKENS, return_tensors="pt").to(DEVICE)
            layers = encoder(**batch, output_hidden_states=True).hidden_states
            weight = batch["attention_mask"][..., None].float()
            middle = (len(layers) - 1) // 2

            def mean(h):
                return (h.float() * weight).sum(1) / weight.sum(1)
            result = {"cls": layers[-1][:, 0].float(), "mean": mean(layers[-1]),
                      "mid": mean(sum(layers[i].float() for i in range(middle, middle + 3)) / 3)}
            if vectors is None:
                vectors = {k: np.zeros((len(texts), v.shape[1]), np.float32) for k, v in result.items()}
            for k, v in result.items():
                vectors[k][rows] = v.cpu().numpy()
    return vectors


# ---------- command ----------
def save(name: str, vectors: np.ndarray) -> None:
    assert np.isfinite(vectors).all() and (np.abs(vectors).sum(1) > 0).all()
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / f"{name}.npy"
    np.save(file, vectors)
    print(name, vectors.shape, hashlib.sha256(file.read_bytes()).hexdigest(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["december", "new"])
    parser.add_argument("--limit", type=int, help="only the first N articles; file names get the ending _first_N")
    parser.add_argument("--encoder", choices=list(ENCODERS), help="new: only this encoder")
    a = parser.parse_args()
    n, ending = a.limit, f"_first_{a.limit}" if a.limit else ""
    start = time.time()
    if a.experiment == "december":
        d = load_corpus()
        for name, bodies in (("thesis", thesis_text(d)), ("plain", plain_text(d))):
            save(f"december_{name}{ending}", december(d.title.tolist()[:n], bodies[:n], name == "thesis"))
    else:
        for model in [a.encoder] if a.encoder else ENCODERS:
            for pooling, vectors in pooled(load()["text"][:n], model, *ENCODERS[model]).items():
                save(f"{model.split('/')[1]}_{pooling}{ending}", vectors)
    print(f"{time.time() - start:.0f} s on {DEVICE}")


if __name__ == "__main__":
    main()
