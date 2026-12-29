"""用 Qwen Base 对小说原文做 LoRA 继续预训练。"""
import math
import os
import tempfile
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from config import BASE_MODEL, mark_prepared, project_paths, read_project_meta, train_config as tc
from novel_text import novel_files, read_novel


BASE_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
BLOCK_SIZE = 256
GRAD_ACCUM = 8
EVAL_INTERVAL = 50
LEARNING_RATE = 1e-4


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("请先运行 python -m pip install -r requirements-pretrain.txt") from exc
    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)


def encode_text(tokenizer, text):
    # 分段编码以控制长小说的中间内存占用。
    chunks = []
    for start in range(0, len(text), 100_000):
        ids = tokenizer.encode(text[start:start + 100_000], add_special_tokens=False)
        chunks.append(np.asarray(ids, dtype=np.int32))
    chunks.append(np.asarray([tokenizer.eos_token_id], dtype=np.int32))
    return np.concatenate(chunks)


def prepare(project):
    paths = project_paths(project)
    files = sorted(novel_files(paths["data_dir"]))
    if not files:
        raise FileNotFoundError("请先上传 TXT 或 EPUB 小说。")
    print(f"加载 {BASE_MODEL} 的分词器…")
    tokenizer = load_tokenizer()
    train_parts, val_parts = [], []
    for path in files:
        text = read_novel(path).strip()
        if len(text) < 2:
            continue
        cut = int(len(text) * 0.9)
        # 在附近有换行时，优先在段落边界切分验证集。
        end = text.find("\n", cut, min(len(text) - 1, cut + 500))
        if end != -1:
            cut = end + 1
        train_parts.append(encode_text(tokenizer, text[:cut]))
        val_parts.append(encode_text(tokenizer, text[cut:]))
        print(f"  读入 {path} ({len(text):,} 字符)")
    if not train_parts or sum(part.size - 1 for part in val_parts) < 16:
        raise ValueError("小说正文太少，无法划分继续预训练的验证集。")
    train_ids, val_ids = np.concatenate(train_parts), np.concatenate(val_parts)
    corpus_id = f"{sha256(train_ids).hexdigest()}:{sha256(val_ids).hexdigest()}"
    os.makedirs(paths["out_dir"], exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=paths["out_dir"], suffix=".tmp", delete=False) as file:
        temp_path = file.name
    try:
        with open(temp_path, "wb") as file:
            np.savez(file, train=train_ids, val=val_ids, corpus_id=corpus_id,
                     base_model=BASE_MODEL, revision=BASE_REVISION)
        os.replace(temp_path, paths["pretrain_data"])
    finally:
        Path(temp_path).unlink(missing_ok=True)
    mark_prepared(project, len(tokenizer), target_vocab_size=len(tokenizer))
    print(f"完成。训练集 {train_ids.size:,} token，验证集 {val_ids.size:,} token。")


def load_base(device):
    import torch
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("请先运行 python -m pip install -r requirements-pretrain.txt") from exc

    config = AutoConfig.from_pretrained(BASE_MODEL, revision=BASE_REVISION).text_config
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, config=config, dtype=dtype,
        device_map={"": device}, use_safetensors=True, use_kernels=False,
    )


def attach_adapter(model, weights=None):
    try:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    except ImportError as exc:
        raise RuntimeError("请先运行 python -m pip install -r requirements-pretrain.txt") from exc

    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
                        "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    if weights is not None:
        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError("LoRA 权重与当前底座不匹配。")
    return model


def read_adapter(path, *, map_location="cpu", mmap=True):
    import torch

    state = torch.load(path, map_location=map_location, weights_only=True, mmap=mmap)
    if (state["base_model"], state["revision"]) != (BASE_MODEL, BASE_REVISION):
        raise ValueError("LoRA 检查点使用了不同的底座版本。")
    return state


def train(project, *, steps, log, save):
    import torch

    paths = project_paths(project)
    if (read_project_meta(project) or {}).get("needs_reprocess"):
        raise ValueError("小说文件已变更，请先重新处理语料。")
    if not os.path.isfile(paths["pretrain_data"]):
        raise FileNotFoundError("请先处理继续预训练语料。")
    with np.load(paths["pretrain_data"], allow_pickle=False) as data:
        if (data["base_model"].item(), data["revision"].item()) != (BASE_MODEL, BASE_REVISION):
            raise ValueError("语料分词器版本已变更，请先重新处理语料。")
        train_ids, val_ids = data["train"], data["val"]
        corpus_id = data["corpus_id"].item()
    block_size = min(BLOCK_SIZE, train_ids.size - 1, val_ids.size - 1)
    blocks_per_epoch = (train_ids.size - 1) // block_size
    device = "cuda" if tc.device == "cuda" and torch.cuda.is_available() else "cpu"
    old = read_adapter(paths["adapter"]) if os.path.isfile(paths["adapter"]) else None
    resume = old is not None and old["corpus_id"] == corpus_id
    step = old["step"] if resume else 0
    total = steps or (old["total_iters"] if resume else math.ceil(blocks_per_epoch / GRAD_ACCUM))
    if step >= total:
        if steps is not None and step > total:
            raise ValueError(f"已训练 {step} 步，请设置更大的总步数。")
        print(f"已完成 {step} 步，可提高总步数后继续训练。")
        log({"type": "done", "iter": step})
        return
    if resume and total == old["total_iters"] and tc.early_stop and old["no_improve"] >= tc.patience:
        print(f"已在第 {step} 步早停，可提高训练总步数后继续。")
        log({"type": "earlystop", "iter": step})
        return

    if not resume:
        Path(paths["log"]).unlink(missing_ok=True)
    log({"type": "meta", "total_iters": total, "base_model": BASE_MODEL})
    print(f"加载 {BASE_MODEL}，训练设备 {device}，进度 {step}/{total} 步…")
    torch.manual_seed(tc.seed)
    base = load_base(device)
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    initial_weights = None if old is None else old["latest"] if resume else old["best"]
    model = attach_adapter(base, initial_weights)
    from peft import get_peft_model_state_dict

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE)
    if resume:
        optimizer.load_state_dict(old["optimizer"])
    best_val = old["best_val"] if resume else math.inf
    best_step = old["iter_num"] if resume else 0
    best_weights = old["best"] if resume else None
    no_improve = old["no_improve"] if resume and total == old["total_iters"] else 0
    del initial_weights, old
    info = {"base_model": BASE_MODEL, "revision": BASE_REVISION, "corpus_id": corpus_id,
            "total_iters": total, "layers": base.config.num_hidden_layers,
            "vocab_size": base.config.vocab_size}

    def loss_at(ids, start):
        x = torch.as_tensor(ids[start:start + block_size + 1], dtype=torch.long, device=device).unsqueeze(0)
        return model(input_ids=x, labels=x, use_cache=False).loss

    def eval_loss(ids):
        count = min(8, (len(ids) - 1) // block_size)
        starts = np.linspace(0, len(ids) - block_size - 1, count, dtype=int)
        return sum(loss_at(ids, start).item() for start in starts) / count

    current_epoch = -1
    model.train()
    for update in range(step, total):
        started = time.monotonic()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for micro in range(GRAD_ACCUM):
            epoch, index = divmod(update * GRAD_ACCUM + micro, blocks_per_epoch)
            if epoch != current_epoch:
                order = np.random.default_rng(tc.seed + epoch).permutation(blocks_per_epoch)
                current_epoch = epoch
            loss = loss_at(train_ids, int(order[index]) * block_size) / GRAD_ACCUM
            train_loss += loss.detach().item()
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, tc.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        completed = update + 1
        elapsed = (time.monotonic() - started) * 1000
        if completed == step + 1 or completed % 10 == 0 or completed == total:
            log({"type": "train", "iter": completed, "loss": round(train_loss, 4),
                 "lr": LEARNING_RATE, "ms_per_it": round(elapsed, 1)})

        if completed != step + 1 and completed % EVAL_INTERVAL and completed != total:
            continue
        model.eval()
        with torch.inference_mode():
            val_loss = eval_loss(val_ids)
        model.train()
        if not math.isfinite(val_loss):
            raise ValueError("验证 loss 不是有限值，已保留上一次检查点。")
        latest = {key: value.detach().to(device="cpu", copy=True)
                  for key, value in get_peft_model_state_dict(model).items()}
        if val_loss < best_val:
            best_val, best_step, best_weights, no_improve = val_loss, completed, latest, 0
        else:
            no_improve += 1
        save({**info, "step": completed, "iter_num": best_step, "best_val": best_val,
              "best": best_weights, "latest": latest, "optimizer": optimizer.state_dict(),
              "no_improve": no_improve}, paths["adapter"])
        log({"type": "eval", "iter": completed, "train_loss": round(train_loss, 4),
             "val_loss": round(val_loss, 4)})
        print(f"[{completed}/{total}] train loss {train_loss:.4f}  val loss {val_loss:.4f}")
        if tc.early_stop and no_improve >= tc.patience:
            log({"type": "earlystop", "iter": completed})
            return
    log({"type": "done", "iter": total})


def generate(project, prompt, *, tokens, temp, top_k, base_only=False, latest=False, device=None):
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    step = None
    weights = None
    if not base_only:
        path = project_paths(project)["adapter"]
        if not os.path.isfile(path):
            raise FileNotFoundError("请等待首次评估保存 LoRA 检查点，或用原始底座续写。")
        # 将权重读入内存，生成期间允许训练进程替换检查点文件。
        state = read_adapter(path, mmap=False)
        weights = state.pop("latest" if latest else "best")
        step = state["step" if latest else "iter_num"]
        del state
    tokenizer = load_tokenizer()
    model = load_base(device)
    if weights is not None:
        model = attach_adapter(model, weights)
    model.eval()
    ids = tokenizer.encode(prompt, add_special_tokens=False) or [tokenizer.eos_token_id]
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                max_new_tokens=tokens, do_sample=True, temperature=temp, top_k=top_k,
                                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    return prompt + tokenizer.decode(output[0, len(ids):].tolist(), skip_special_tokens=True), step
