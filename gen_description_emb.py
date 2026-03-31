#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import gc
import pickle
import argparse
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from huggingface_hub import login


parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="Only process first N items")
parser.add_argument("--gen_batch_size", type=int, default=4, help="Batch size for description generation")
parser.add_argument("--emb_batch_size", type=int, default=16, help="Batch size for embedding")
parser.add_argument("--max_new_tokens", type=int, default=64)
parser.add_argument("--max_emb_len", type=int, default=128)
parser.add_argument("--df_path", type=str, default="./Dataset/i3fresh")
args = parser.parse_args()


def save_pickle(obj, file_name):
    file_path = os.path.join(args.df_path, file_name)
    tmp_path = file_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, file_path)
    print("saved {} -> {}".format(len(obj) if hasattr(obj, "__len__") else "object", file_path))


def load_pickle(file_name, default=None):
    file_path = os.path.join(args.df_path, file_name)
    if os.path.isfile(file_path):
        with open(file_path, "rb") as f:
            obj = pickle.load(f)
        print("loaded {} from {}".format(len(obj) if hasattr(obj, "__len__") else "object", file_path))
        return obj
    return default


def batched(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


login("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")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"


product_list = load_pickle("product_list")
text_list = load_pickle("text_list")

if product_list is None:
    raise FileNotFoundError("product_list not found")
if text_list is None:
    raise FileNotFoundError("text_list not found")

if not isinstance(product_list, pd.DataFrame):
    product_list = pd.DataFrame(product_list)

if "text" not in product_list.columns:
    raise ValueError("product_list does not contain column 'text'.")


def recover_text(x):
    if pd.isna(x):
        return ""
    idx = int(x)
    if idx <= 0 or idx > len(text_list):
        return ""
    return text_list[idx - 1]   


product_list["raw_text"] = product_list["text"].apply(recover_text)
df_unique = product_list[["raw_text"]].drop_duplicates().reset_index(drop=True)

if args.limit is not None:
    df_unique = df_unique.iloc[:args.limit].reset_index(drop=True)

print("Total unique texts:", len(df_unique))
if len(df_unique) > 0:
    print("Sample text:", df_unique["raw_text"].iloc[0])


# Generate description_list

gen_tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    use_fast=True,
    trust_remote_code=True,
    padding_side="left",
)

if gen_tokenizer.pad_token_id is None:
    gen_tokenizer.pad_token_id = gen_tokenizer.eos_token_id

llama_gen = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
).eval()


def build_prompt(raw_text):
    return (
        "你是一名電商平台的消費者，你看到以下商品資訊，且想購買該產品，"
        "請撰寫一段對該產品的描述，回答請使用繁體中文，不超過30字，無需標題。\n\n"
        "【商品資訊】：{}\n"
        "【回答】：".format(raw_text)
    )


def generate_batch(prompts, max_new_tokens=64):
    inputs = gen_tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(llama_gen.device)

    with torch.no_grad():
        outputs = llama_gen.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            pad_token_id=gen_tokenizer.eos_token_id
        )

    input_len = inputs["input_ids"].shape[1]
    decoded = gen_tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
    decoded = [x.strip() for x in decoded]

    del inputs, outputs
    return decoded


description_list = load_pickle("description_list", default=[])

if len(description_list) > len(df_unique):
    print("description_list length invalid. Resetting.")
    description_list = []

start = len(description_list)
print("Resume description generation from {}/{}".format(start, len(df_unique)))

rows_to_process = df_unique.iloc[start:]["raw_text"].tolist()

for batch_texts in tqdm(list(batched(rows_to_process, args.gen_batch_size)), desc="Generating descriptions"):
    prompts = [build_prompt(t) for t in batch_texts]

    try:
        outputs = generate_batch(prompts, max_new_tokens=args.max_new_tokens)

        for text in outputs:
            description_list.append(text)

        if len(description_list) % 50 == 0:
            save_pickle(description_list, "description_list")

    except Exception as e:
        print("[Generation error] {}".format(e))
        break

save_pickle(description_list, "description_list")

if len(description_list) != len(df_unique):
    raise RuntimeError(
        "description_list length ({}) != unique text length ({})".format(
            len(description_list), len(df_unique)
        )
    )

# release generation model
del llama_gen
del gen_tokenizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()


# Generate description_embedding

emb_tokenizer = AutoTokenizer.from_pretrained(model_id)
if emb_tokenizer.pad_token_id is None:
    emb_tokenizer.pad_token_id = emb_tokenizer.eos_token_id
emb_tokenizer.padding_side = "right"

llama_emb = AutoModel.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
).eval()


def encode_texts_batched(texts, batch_size=16, max_len=128):
    emb_list = []

    for text_batch in tqdm(list(batched(texts, batch_size)), desc="Encoding descriptions"):
        toks = emb_tokenizer(
            text_batch,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt"
        ).to(llama_emb.device)

        with torch.no_grad():
            h = llama_emb(**toks).last_hidden_state
            attn = toks["attention_mask"].unsqueeze(-1)
            masked_h = h * attn
            denom = attn.sum(dim=1).clamp(min=1)
            pooled = masked_h.sum(dim=1) / denom

        emb_list.extend(pooled.cpu().float().tolist())

        del toks, h, attn, masked_h, denom, pooled

    return emb_list


description_embedding = encode_texts_batched(
    description_list,
    batch_size=args.emb_batch_size,
    max_len=args.max_emb_len
)

save_pickle(description_embedding, "description_embedding")

print("\nDone.")
print("description_list size:", len(description_list))
print("description_embedding size:", len(description_embedding))
print("embedding dim:", len(description_embedding[0]) if len(description_embedding) > 0 else "N/A")
