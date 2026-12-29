"""可视化控制面板后端（Flask）——多项目版。
启动后浏览器打开 http://127.0.0.1:5000
功能：项目管理、数据上传、一键处理、按项目训练/续写、实时 loss 曲线。
"""
import os
import re
import sys
import json
import math
import pickle
import subprocess
import threading
from functools import lru_cache
from pathlib import Path

import psutil
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from config import (BASE_MODEL, DEFAULT_VOCAB_SIZE, PRESETS, PRETRAINED, PROJECTS_DIR, SCRATCH,
                    ModelConfig, has_hybrid_layout, normalize_preset, preset_vocab_size,
                    project_paths, read_project_meta as load_meta, save_project_meta as save_meta)
from novel_text import EpubError, NOVEL_EXTENSIONS, corpus_size, novel_files, read_epub

HERE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024   # 单次上传上限 500MB

_proc_lock = threading.Lock()
_pretrain_generate_lock = threading.Lock()
_checkpoint_read_lock = threading.Lock()
_gen_cache = {}   # {project_name: (model, tokenizer, ckpt_mtime)}
_preparations = {}  # 保存本次面板启动的处理进程，用退出码区分成功和失败。

# 数据量 → 推荐预设 (上限MB, 预设名)
_RECO_TABLE = [(5, "micro"), (30, "tiny"), (150, "small"), (1e9, "medium")]
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")   # 合法项目名


def valid_name(name):
    return bool(name and NAME_RE.match(name))


def _python_script(args):
    """取 Python 直接运行的脚本及其参数。"""
    for arg in args:
        if arg in ("-W", "-X"):
            next(args, None)
        elif arg == "--":
            return next(args, "")
        elif arg.startswith(("-c", "-m")):
            break
        elif not arg.startswith("-"):
            return arg
    return ""


def _project_workers():
    """按脚本、工作目录和项目名识别进程，允许恢复 PID 文件丢失的任务。"""
    workdir = Path(PROJECTS_DIR).resolve().parent
    scripts = {"train.py": "training", "prepare_data.py": "preparing"}
    workers = {}
    for proc in psutil.process_iter():
        try:
            if not proc.name().lower().startswith("python"):
                continue
            args = iter(proc.cmdline()[1:])
            script = _python_script(args)
            filename = Path(script).name.lower()
            if filename not in scripts:
                continue
            cwd = Path(proc.cwd()).resolve()
            if cwd != workdir or not proc.is_running():
                continue
            if (cwd / script).resolve() != Path(HERE, filename).resolve():
                continue
            project = None
            for arg in args:
                if arg == "--project":
                    project = next(args, None)
                elif arg.startswith("--project="):
                    project = arg.partition("=")[2]
            if valid_name(project):
                workers[scripts[filename], project] = proc
        except (psutil.Error, OSError):
            # 进程可能在枚举期间退出，或属于其他用户。
            continue
    return workers


def recommend_preset(mb):
    for limit, preset in _RECO_TABLE:
        if mb < limit:
            return preset
    return "medium"


def needs_tokenizer_reprocess(meta):
    prepared_vocab = meta.get("target_vocab_size", DEFAULT_VOCAB_SIZE)
    return prepared_vocab != preset_vocab_size(meta.get("preset"))


def prepared_path(paths, pretrained):
    return paths["pretrain_data"] if pretrained else paths["train_bin"]


def model_path(paths, pretrained):
    return paths["adapter"] if pretrained else paths["ckpt"]


@app.route("/")
def index():
    return send_from_directory(HERE, "dashboard.html")


def project_status(name, workers):
    """汇总一个项目的状态：数据量、是否已处理、有无模型、是否在训练。"""
    p = project_paths(name)
    meta = load_meta(name) or {}
    pretrained = meta.get("mode") == PRETRAINED
    files = novel_files(p["data_dir"])
    data_files = [{"name": path.name, "size": path.stat().st_size} for path in files]
    total = sum(corpus_size(path) for path in files)
    preparation = _preparations.get(name)
    try:
        last_training = os.path.getmtime(p["log"])
    except OSError:
        last_training = 0
    return {
        "name": name,
        "mode": PRETRAINED if pretrained else SCRATCH,
        "base_model": BASE_MODEL if pretrained else None,
        "preset": None if pretrained else normalize_preset(meta.get("preset", "tiny")),
        "data_files": data_files,
        "data_mb": round(total / 1e6, 1),
        "recommended_preset": None if pretrained else recommend_preset(total / 1e6),
        "last_training": last_training,
        "needs_tokenizer_reprocess": not pretrained and needs_tokenizer_reprocess(meta),
        "prepared": os.path.exists(prepared_path(p, pretrained)),
        "needs_reprocess": meta.get("needs_reprocess", False),
        "has_ckpt": os.path.exists(model_path(p, pretrained)),
        "training": ("training", name) in workers,
        "preparing": ("preparing", name) in workers,
        "prepare_failed": preparation is not None and preparation.poll() not in (None, 0),
    }


@app.route("/api/projects")
def api_projects():
    """列出所有项目及其状态。"""
    names = []
    if os.path.isdir(PROJECTS_DIR):
        names = [d for d in os.listdir(PROJECTS_DIR)
                 if os.path.isdir(os.path.join(PROJECTS_DIR, d))]
    workers = _project_workers()
    return jsonify({"projects": [project_status(n, workers) for n in sorted(names)]})


@app.route("/api/projects", methods=["POST"])
def api_create_project():
    """新建项目：只需项目名。预设先留空，等上传数据后按数据量自动推荐。"""
    data = request.get_json(force=True) or {}
    name = (data.get("name") or "").strip()
    mode = data.get("mode", SCRATCH)
    if mode not in (SCRATCH, PRETRAINED):
        return jsonify({"ok": False, "msg": "无效的训练模式"}), 400
    if not valid_name(name):
        return jsonify({"ok": False, "msg": "项目名只能含字母数字下划线中划线，长度1-40"}), 400
    p = project_paths(name)
    meta = {"name": name, "mode": mode, "created": "new", "data_files": [],
            "prepared": False, "needs_reprocess": False}
    if mode == PRETRAINED:
        meta["base_model"] = BASE_MODEL
    else:
        meta.update(preset="tiny", preset_auto=True, vocab_size=DEFAULT_VOCAB_SIZE)
    with _proc_lock:
        if os.path.exists(p["root"]):
            return jsonify({"ok": False, "msg": "项目已存在"}), 400
        os.makedirs(p["data_dir"], exist_ok=True)
        os.makedirs(p["out_dir"], exist_ok=True)
        save_meta(name, meta)
    return jsonify({"ok": True, "name": name})


@app.route("/api/projects/<name>/upload", methods=["POST"])
def api_upload(name):
    """上传 TXT 和 EPUB 到项目 data/，已处理过的项目标记需重处理。"""
    if not valid_name(name) or not os.path.isdir(project_paths(name)["root"]):
        return jsonify({"ok": False, "msg": "项目不存在"}), 404
    p = project_paths(name)
    files = request.files.getlist("files")
    if not files:
        return jsonify({"ok": False, "msg": "没有收到文件"}), 400
    uploads = []
    for fs in files:
        filename = (fs.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        stem, ext = os.path.splitext(filename)
        if ext.lower() not in NOVEL_EXTENSIONS:
            continue
        if filename.isascii():
            fn = secure_filename(filename)
            if os.path.splitext(fn)[1].lower() != ext.lower():
                continue
        else:
            # 保留中文书名，并替换 Windows 文件名不允许的字符。
            stem = re.sub(r'[<>:"|?*\x00-\x1f]', "_", stem).strip(" .")
            if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]",
                            stem.split(".", 1)[0].rstrip(), re.IGNORECASE):
                stem = "_" + stem
            fn = (stem or "novel") + ext
        if ext.lower() == ".epub":
            try:
                read_epub(fs.stream)
            except EpubError as exc:
                return jsonify({"ok": False, "msg": f"{fn}：{exc}"}), 400
            fs.stream.seek(0)
        uploads.append((fs, fn))
    if not uploads:
        return jsonify({"ok": False, "msg": "只接受 .txt 和 .epub 文件"}), 400
    with _proc_lock:
        meta = load_meta(name) or {}
        pretrained = meta.get("mode") == PRETRAINED
        if pretrained:
            workers = _project_workers()
            if ("training", name) in workers or ("preparing", name) in workers:
                return jsonify({"ok": False, "msg": "请等待当前处理或训练结束"}), 409
        if os.path.exists(prepared_path(p, pretrained)):
            meta["needs_reprocess"] = True
            save_meta(name, meta)
        for fs, fn in uploads:
            fs.save(os.path.join(p["data_dir"], fn))
        if not pretrained and meta.get("preset_auto", True):
            total = sum(corpus_size(path) for path in novel_files(p["data_dir"]))
            meta["preset"] = recommend_preset(total / 1e6)
        save_meta(name, meta)
    return jsonify({"ok": True, "saved": [fn for _, fn in uploads],
                    "preset": normalize_preset(meta.get("preset")),
                    "needs_reprocess": meta.get("needs_reprocess", False)})


@app.route("/api/projects/<name>/recommend")
def api_recommend(name):
    """按当前数据总量推荐预设。"""
    if not valid_name(name):
        return jsonify({"ok": False, "msg": "非法项目名"}), 400
    p = project_paths(name)
    total = sum(corpus_size(path) for path in novel_files(p["data_dir"]))
    mb = total / 1e6
    if (load_meta(name) or {}).get("mode") == PRETRAINED:
        return jsonify({"ok": True, "data_mb": round(mb, 1), "base_model": BASE_MODEL})
    return jsonify({"ok": True, "data_mb": round(mb, 1),
                    "preset": recommend_preset(mb)})


@app.route("/api/projects/<name>/preset", methods=["POST"])
def api_set_preset(name):
    """更新项目预设（处理/训练前可改）。"""
    data = request.get_json(force=True) or {}
    preset = normalize_preset(data.get("preset"))
    if not isinstance(preset, str) or preset not in PRESETS:
        return jsonify({"ok": False, "msg": "无效预设"}), 400
    with _proc_lock:
        meta = load_meta(name)
        if meta is None:
            return jsonify({"ok": False, "msg": "项目不存在"}), 404
        if meta.get("mode") == PRETRAINED:
            return jsonify({"ok": False, "msg": "继续预训练项目使用固定底座"}), 409
        current = normalize_preset(meta.get("preset"))
        changes_vocab = preset_vocab_size(preset) != preset_vocab_size(current)
        if changes_vocab:
            p = project_paths(name)
            workers = _project_workers()
            if ("training", name) in workers or ("preparing", name) in workers:
                return jsonify({"ok": False, "msg": "请等待当前处理或训练结束"}), 409
            if os.path.exists(p["ckpt"]):
                return jsonify({"ok": False, "msg": "原项目已有模型，请新建项目试用不同词表或架构"}), 409
        meta["preset"] = preset
        meta["preset_auto"] = False   # 用户手动选过，之后上传不再自动改
        save_meta(name, meta)
    return jsonify({"ok": True})


@app.route("/api/projects/<name>/prepare", methods=["POST"])
def api_prepare(name):
    """后台跑 prepare_data.py --project name。用 .prep PID 文件跟踪。"""
    if not valid_name(name) or not os.path.isdir(project_paths(name)["root"]):
        return jsonify({"ok": False, "msg": "项目不存在"}), 404
    p = project_paths(name)
    prep_pid = p["pid"] + ".prep"
    with _proc_lock:
        workers = _project_workers()
        if ("preparing", name) in workers:
            return jsonify({"ok": False, "msg": "正在处理中"}), 400
        if ("training", name) in workers:
            return jsonify({"ok": False, "msg": "请先停止训练"}), 409
        # 数据检查
        if not novel_files(p["data_dir"]):
            return jsonify({"ok": False, "msg": "请先上传 TXT 或 EPUB 小说"}), 400
        with open(os.path.join(p["out_dir"], "prepare.log"), "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", os.path.join(HERE, "prepare_data.py"), "--project", name],
                cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        with open(prep_pid, "w") as f:
            f.write(str(proc.pid))
        _preparations[name] = proc
    return jsonify({"ok": True, "pid": proc.pid})


@app.route("/api/projects/<name>/prepare_log")
def api_prepare_log(name):
    """返回处理日志的尾部内容，供前端实时显示进度。"""
    if not valid_name(name):
        return jsonify({"ok": False, "msg": "非法项目名"}), 400
    log_path = os.path.join(project_paths(name)["out_dir"], "prepare.log")
    text = ""
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()[-4000:]   # 只取尾部，避免过大
        except OSError:
            pass
    return jsonify({"ok": True, "log": text})


def _require_project():
    """从 query/body 取项目名并校验存在。返回 (name, paths) 或 (None, error_response)。"""
    name = request.args.get("project") or (request.get_json(silent=True) or {}).get("project")
    if not valid_name(name) or not os.path.isdir(project_paths(name)["root"]):
        return None, (jsonify({"ok": False, "msg": "项目不存在或未指定"}), 404)
    return name, project_paths(name)


@lru_cache(maxsize=32)
def checkpoint_metadata(path, mtime_ns, size, pretrained=False):
    """每个文件版本只读取一次，张量留在 meta 设备上。"""
    import torch

    with _checkpoint_read_lock, torch.serialization.safe_globals([ModelConfig]):
        if pretrained:
            from pretrain import read_adapter
            ckpt = read_adapter(path, map_location="meta")
            val_loss = float(ckpt["best_val"])
            return {"base_model": ckpt["base_model"], "layers": ckpt["layers"],
                    "vocab_size": ckpt["vocab_size"], "iter": ckpt["iter_num"],
                    "val_loss": val_loss if math.isfinite(val_loss) else None}
        try:
            ckpt = torch.load(path, map_location="meta", mmap=True, weights_only=True)
        except RuntimeError as exc:
            if "mmap can only be used with files saved" not in str(exc):
                raise
            ckpt = torch.load(path, map_location="meta", weights_only=True)

    cfg = ckpt["model_config"]
    preset = next((name for name, spec in PRESETS.items()
                   if all(getattr(cfg, key, None) == value
                          for key, value in spec.items() if key != "vocab_size")), None)
    val_loss = float(ckpt["best_val"])
    return {"preset": preset, "hybrid": has_hybrid_layout(cfg), "layers": cfg.n_layer, "vocab_size": cfg.vocab_size,
            "iter": int(ckpt["iter_num"]), "val_loss": val_loss if math.isfinite(val_loss) else None}


def checkpoint_summary(path, pretrained=False):
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return {"path": path, "unavailable": True}
    try:
        return {"path": path, **checkpoint_metadata(path, stat.st_mtime_ns, stat.st_size, pretrained)}
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ImportError,
            AttributeError, KeyError, TypeError, ValueError):
        return {"path": path, "unavailable": True}


@app.route("/api/metrics")
def api_metrics():
    """读取指定项目的训练日志，返回指标点。"""
    name, p = _require_project()
    if name is None:
        return p
    pretrained = (load_meta(name) or {}).get("mode") == PRETRAINED
    train_pts, eval_pts, meta = [], [], {}
    done, early_stop, error, final_step = False, False, None, None
    if os.path.exists(p["log"]):
        with open(p["log"], "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = r.get("type")
                if t == "train":
                    train_pts.append(r)
                elif t == "eval":
                    eval_pts.append(r)
                elif t == "meta":
                    meta = r
                    done, early_stop, error, final_step = False, False, None, None
                elif t in ("done", "earlystop"):
                    done = True
                    early_stop = early_stop or t == "earlystop"
                    final_step = r.get("iter")
                elif t == "error":
                    error = r.get("msg")
    return jsonify({"train": train_pts, "eval": eval_pts, "meta": meta, "done": done, "error": error,
                    "early_stop": early_stop, "final_step": final_step,
                    "checkpoint": checkpoint_summary(model_path(p, pretrained), pretrained)})


@app.route("/api/status")
def api_status():
    """返回指定项目的训练状态。"""
    name, p = _require_project()
    if name is None:
        return p
    workers = _project_workers()
    proc = workers.get(("training", name))
    meta = load_meta(name) or {}
    pretrained = meta.get("mode") == PRETRAINED
    prepared = os.path.exists(prepared_path(p, pretrained))
    needs_reprocess = prepared and (bool(meta.get("needs_reprocess")) if pretrained
                                    else needs_tokenizer_reprocess(meta))
    return jsonify({"training": proc is not None, "pid": proc.pid if proc else None,
                    "preparing": ("preparing", name) in workers,
                    "has_ckpt": os.path.exists(model_path(p, pretrained)),
                    "prepared": prepared,
                    "needs_tokenizer_reprocess": needs_reprocess})


@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    name, p = _require_project()
    if name is None:
        return p
    with _proc_lock:
        workers = _project_workers()
        if ("training", name) in workers:
            return jsonify({"ok": False, "msg": "训练已在运行中"}), 400
        if ("preparing", name) in workers:
            return jsonify({"ok": False, "msg": "请等待数据处理完成"}), 409
        meta = load_meta(name) or {}
        pretrained = meta.get("mode") == PRETRAINED
        if not os.path.exists(prepared_path(p, pretrained)):
            return jsonify({"ok": False, "msg": "请先处理数据"}), 400
        if pretrained and meta.get("needs_reprocess"):
            return jsonify({"ok": False, "msg": "小说文件已变更，请先重新处理语料"}), 409
        if not pretrained and needs_tokenizer_reprocess(meta):
            return jsonify({"ok": False, "msg": "预设词表已变更，请重新处理语料"}), 409
        args = [sys.executable, os.path.join(HERE, "train.py"), "--project", name]
        steps = (request.get_json(silent=True) or {}).get("steps")
        if steps is not None:
            if not pretrained or type(steps) is not int or steps < 1:
                return jsonify({"ok": False, "msg": "训练总步数必须是正整数"}), 400
            args.extend(["--steps", str(steps)])
        if pretrained:
            _gen_cache.clear()  # 释放可能留在 GPU 上的从头训练模型。
        if _pretrain_generate_lock.locked():
            return jsonify({"ok": False, "msg": "请等待当前续写完成后再开始训练"}), 409
        proc = subprocess.Popen(args, cwd=HERE)
        with open(p["pid"], "w") as f:
            f.write(str(proc.pid))
    return jsonify({"ok": True, "pid": proc.pid})


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    name, p = _require_project()
    if name is None:
        return p
    with _proc_lock:
        proc = _project_workers().get(("training", name))
        if proc is None or not proc.is_running():
            return jsonify({"ok": False, "msg": "训练未在运行"}), 400
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/F", "/T"],
                           capture_output=True, timeout=10, check=True)
        except Exception as e:
            return jsonify({"ok": False, "msg": f"停止失败: {e}"}), 500
        if os.path.exists(p["pid"]):
            try:
                os.remove(p["pid"])
            except OSError:
                pass
    return jsonify({"ok": True})


def _load_gen_model(name):
    """按需加载某项目的生成模型；按 ckpt mtime 缓存，训练中用 CPU。"""
    import torch, time
    from tokenizers import Tokenizer
    from model import GPT
    p = project_paths(name)
    mtime = os.path.getmtime(p["ckpt"])
    cached = _gen_cache.get(name)
    if cached and cached[2] == mtime:
        return cached[0], cached[1]

    training = ("training", name) in _project_workers()
    device = "cpu" if training else ("cuda" if torch.cuda.is_available() else "cpu")

    last_err = None
    for _ in range(3):
        try:
            ck = torch.load(p["ckpt"], map_location=device, weights_only=False)
            break
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    else:
        raise RuntimeError(f"模型读取失败（训练正在写入，稍后再试）: {last_err}")

    tok = Tokenizer.from_file(p["tokenizer"])
    m = GPT(ck["model_config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    _gen_cache[name] = (m, tok, mtime)
    return m, tok


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """用指定项目的模型续写。异常一律转 JSON。"""
    try:
        name, p = _require_project()
        if name is None:
            return p
        data = request.get_json(force=True) or {}
        prompt = data.get("prompt", "")
        tokens = int(data.get("tokens", 200))
        temp = float(data.get("temp", 0.8))
        top_k = int(data.get("top_k", 200))
        if (load_meta(name) or {}).get("mode") == PRETRAINED:
            from pretrain import generate
            base_only = data.get("base_only") is True
            if not base_only and not os.path.exists(p["adapter"]):
                return jsonify({"ok": False, "msg": "请等待首次评估保存 LoRA 检查点，或用原始底座续写"}), 400
            if not 1 <= tokens <= 2048 or not math.isfinite(temp) or temp <= 0 or top_k < 0:
                return jsonify({"ok": False, "msg": "生成参数无效"}), 400
            with _proc_lock:
                if not _pretrain_generate_lock.acquire(blocking=False):
                    return jsonify({"ok": False, "msg": "正在生成续写，请稍候"}), 409
            try:
                workers = _project_workers()
                training = ("training", name) in workers
                any_training = any(kind == "training" for kind, _ in workers)
                import torch
                device = "cpu" if any_training or not torch.cuda.is_available() else "cuda"
                if device == "cuda":
                    _gen_cache.clear()
                text, step = generate(name, prompt, tokens=tokens, temp=temp, top_k=top_k,
                                      base_only=base_only, latest=training, device=device)
            finally:
                _pretrain_generate_lock.release()
            return jsonify({"ok": True, "text": text, "step": step, "device": device})
        if not os.path.exists(p["ckpt"]):
            return jsonify({"ok": False, "msg": "该项目还没有训练好的模型"}), 400
        checkpoint = checkpoint_summary(p["ckpt"])
        if checkpoint and checkpoint.get("hybrid") is False:
            return jsonify({"ok": False, "msg": "该检查点使用旧架构，请先训练混合模型"}), 409
        import torch
        model, tok = _load_gen_model(name)
        device = next(model.parameters()).device
        if prompt:
            ids = tok.encode(prompt).ids
        else:
            bos = tok.token_to_id("<bos>")
            ids = [bos if bos is not None else 0]
        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
        with torch.no_grad():
            y = model.generate(x, max_new_tokens=tokens, temperature=temp, top_k=top_k)
        return jsonify({"ok": True, "text": tok.decode(y[0].tolist())})
    except Exception as e:
        import traceback
        return jsonify({"ok": False, "msg": str(e), "detail": traceback.format_exc()}), 500


if __name__ == "__main__":
    os.makedirs(PROJECTS_DIR, exist_ok=True)
    print("面板已启动，请在浏览器打开:  http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
