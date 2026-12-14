"""SuSu GPT Training Control Center — local process control and live telemetry."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import streamlit as st

from susu_gpt_zero.control import write_control

st.set_page_config(page_title="SuSu GPT Training Control Center", page_icon="🧠", layout="wide")
st.title("🧠 SuSu GPT Training Control Center")
st.caption("本地训练控制台 · 实时监控 · 版本审计 · 可协作暂停/恢复/停止")
ROOT = Path.cwd()
RUNS = ROOT / "runs"
CHECKPOINTS = ROOT / "checkpoints"
DATA = ROOT / "data"
RUNS.mkdir(exist_ok=True)


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_jsonl(path: Path, limit: int = 500):
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError:
        return rows
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def latest_run_dir():
    candidates = sorted((p for p in RUNS.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


@st.fragment(run_every="2s")
def live_monitor():
    run_dir = Path(st.session_state.get("run_dir", "")) if st.session_state.get("run_dir") else latest_run_dir()
    if not run_dir or not run_dir.exists():
        st.info("尚无训练任务。请在下方创建一个训练任务。")
        return
    events_path = run_dir / "events.jsonl"
    control_path = run_dir / "control.json"
    events = read_jsonl(events_path)
    metrics = [e for e in events if e.get("event") == "training_metric"]
    latest = metrics[-1] if metrics else {}
    state = read_json(control_path, {"command": "run"})
    proc = st.session_state.get("training_process")
    process_meta = read_json(run_dir / "pid.json", {})
    if proc is not None:
        running = proc.poll() is None
    else:
        try:
            os.kill(int(process_meta.get("pid", -1)), 0)
            running = int(process_meta.get("pid", -1)) > 0
        except (OSError, ValueError, TypeError):
            running = False
    process_mode = st.session_state.get("process_mode", process_meta.get("mode", "training"))
    controllable = running and process_mode == "training"
    status = "运行中" if running and state.get("command") == "run" else (
        "已暂停" if running and state.get("command") == "pause" else
        "正在停止" if running and state.get("command") == "stop" else
        ("已结束" if events and events[-1].get("event") in {"training_completed", "training_stopped"} else "未运行")
    )
    a, b, c, d = st.columns(4)
    a.metric("任务状态", status)
    b.metric("训练步数", latest.get("step", 0))
    b2 = latest.get("validation_loss", latest.get("train_loss", 0))
    c.metric("验证损失", f"{b2:.4f}" if isinstance(b2, (int, float)) else "—")
    acc = latest.get("validation_accuracy", latest.get("batch_accuracy"))
    d.metric("准确率", f"{acc:.2%}" if isinstance(acc, (int, float)) else "—")
    st.caption(f"任务目录：{run_dir}")
    col1, col2, col3 = st.columns(3)
    if col1.button("⏸ 暂停", disabled=not controllable or state.get("command") == "pause", key="pause_job"):
        write_control(control_path, "pause")
        st.rerun()
    if col2.button("▶ 恢复", disabled=not controllable or state.get("command") != "pause", key="resume_job"):
        write_control(control_path, "run")
        st.rerun()
    if col3.button("■ 请求停止并保存检查点", disabled=not controllable, key="stop_job"):
        write_control(control_path, "stop")
        st.rerun()
    if metrics:
        st.subheader("训练损失与验证损失")
        loss_data = {}
        if any("batch_loss" in x for x in metrics):
            loss_data["batch_loss"] = [x.get("batch_loss") for x in metrics]
        if any("sft_batch_loss" in x for x in metrics):
            loss_data["sft_batch_loss"] = [x.get("sft_batch_loss") for x in metrics]
        if any("validation_loss" in x for x in metrics):
            loss_data["validation_loss"] = [x.get("validation_loss") for x in metrics]
        if loss_data:
            st.line_chart(loss_data)
        st.subheader("准确率变化")
        accuracy_data = {}
        for key in ("validation_accuracy", "batch_accuracy", "sft_batch_response_accuracy"):
            values = [x.get(key) for x in metrics]
            if any(v is not None for v in values):
                accuracy_data[key] = values
        if accuracy_data:
            st.line_chart(accuracy_data)
    st.subheader("实时事件流")
    st.dataframe(list(reversed(events[-30:])), use_container_width=True, hide_index=True)
    log_path = run_dir / "process.log"
    if log_path.exists():
        with st.expander("训练进程日志"):
            st.code("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]))


st.subheader("实时训练监控")
live_monitor()

st.divider()
st.subheader("创建训练任务")
corpora = sorted(DATA.rglob("*.txt")) if DATA.exists() else []
with st.form("start_training"):
    corpus_default = str(corpora[0]) if corpora else ""
    corpus_value = st.text_input("训练语料 TXT 路径", value=corpus_default, placeholder="data/my_corpus.txt")
    validation_value = st.text_input("独立验证语料路径（可选）", value="")
    output_value = st.text_input("检查点输出路径", value="checkpoints/control-center-model.pt")
    version_value = st.text_input("模型版本标签", value="0.6.0")
    steps_value = st.number_input("训练步数", min_value=1, max_value=100000, value=200, step=10)
    eval_value = st.number_input("评测间隔", min_value=1, max_value=10000, value=25, step=5)
    batch_value = st.number_input("Batch size", min_value=1, max_value=256, value=4)
    block_value = st.number_input("上下文长度", min_value=8, max_value=512, value=32, step=8)
    tokenizer_value = st.selectbox("Tokenizer", ["zh", "char"])
    start = st.form_submit_button("🚀 启动训练", type="primary")
if start:
    corpus = Path(corpus_value).expanduser()
    if not corpus.is_absolute():
        corpus = (ROOT / corpus).resolve()
    if not corpus.is_file():
        st.error("找不到训练语料文件，请检查路径。")
    else:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True)
        control_path = run_dir / "control.json"
        events_path = run_dir / "events.jsonl"
        log_path = run_dir / "process.log"
        write_control(control_path, "run")
        output_path = Path(output_value)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        command = [
            sys.executable, "-m", "susu_gpt_zero.train",
            "--text", str(corpus), "--steps", str(int(steps_value)),
            "--eval-interval", str(int(eval_value)), "--batch-size", str(int(batch_value)),
            "--block-size", str(int(block_value)), "--tokenizer", tokenizer_value,
            "--version", version_value, "--out", str(output_path),
            "--control-file", str(control_path), "--events-out", str(events_path),
        ]
        if validation_value.strip():
            validation = Path(validation_value).expanduser()
            if not validation.is_absolute():
                validation = (ROOT / validation).resolve()
            command.extend(["--validation-text", str(validation)])
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        st.session_state["training_process"] = process
        (run_dir / "pid.json").write_text(json.dumps({"pid": process.pid, "mode": "training"}), encoding="utf-8")
        st.session_state["process_mode"] = "training"
        st.session_state["run_dir"] = str(run_dir)
        st.success(f"训练进程已启动，PID={process.pid}")
        st.rerun()

st.divider()
st.subheader("启动监督微调（SFT）")
with st.form("start_sft"):
    sft_base = st.text_input("SFT 基线检查点", value="checkpoints/susu-gpt-zero.pt")
    sft_train = st.text_input("已审核训练 JSONL", value="data/approved_sft.jsonl")
    sft_validation = st.text_input("独立验证 JSONL", value="data/sft_validation.jsonl")
    sft_manifest = st.text_input("数据来源 Manifest（可选）", value="")
    sft_output = st.text_input("SFT 检查点输出路径", value="checkpoints/susu-gpt-sft.pt")
    sft_version = st.text_input("SFT 版本标签", value="0.7.0")
    sft_steps = st.number_input("SFT 训练步数", min_value=1, max_value=100000, value=200, step=10)
    sft_batch = st.number_input("SFT Batch size", min_value=1, max_value=256, value=4)
    start_sft = st.form_submit_button("🧪 启动 SFT")
if start_sft:
    paths = [Path(value).expanduser() for value in (sft_base, sft_train, sft_validation)]
    paths = [p if p.is_absolute() else (ROOT / p).resolve() for p in paths]
    if not all(p.is_file() for p in paths):
        st.error("基线检查点、训练 JSONL 或验证 JSONL 文件不存在。")
    elif paths[1].resolve() == paths[2].resolve():
        st.error("训练 JSONL 和验证 JSONL 必须是不同文件。")
    else:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-sft-" + uuid.uuid4().hex[:6]
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True)
        control_path = run_dir / "control.json"
        events_path = run_dir / "events.jsonl"
        log_path = run_dir / "process.log"
        write_control(control_path, "run")
        output_path = Path(sft_output).expanduser()
        if not output_path.is_absolute():
            output_path = (ROOT / output_path).resolve()
        command = [
            sys.executable, "-m", "susu_gpt_zero.sft",
            "--checkpoint", str(paths[0]), "--train-jsonl", str(paths[1]),
            "--validation-jsonl", str(paths[2]), "--steps", str(int(sft_steps)),
            "--batch-size", str(int(sft_batch)), "--version", sft_version,
            "--out", str(output_path), "--control-file", str(control_path),
            "--events-out", str(events_path),
        ]
        if sft_manifest.strip():
            manifest_path = Path(sft_manifest).expanduser()
            if not manifest_path.is_absolute():
                manifest_path = (ROOT / manifest_path).resolve()
            if not manifest_path.is_file():
                st.error("Manifest 文件不存在。")
                st.stop()
            command.extend(["--manifest", str(manifest_path)])
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        st.session_state["training_process"] = process
        (run_dir / "pid.json").write_text(json.dumps({"pid": process.pid, "mode": "training"}), encoding="utf-8")
        st.session_state["process_mode"] = "training"
        st.session_state["run_dir"] = str(run_dir)
        st.success(f"SFT 进程已启动，PID={process.pid}")
        st.rerun()

st.divider()
st.subheader("教师 API 状态")
teacher_configured = bool(os.getenv("SUSU_TEACHER_BASE_URL") and os.getenv("SUSU_TEACHER_MODEL") and os.getenv("SUSU_TEACHER_API_KEY"))
st.metric("教师 API 配置", "已配置" if teacher_configured else "未配置")
st.caption("仅显示环境变量配置状态，不展示密钥。实际请求状态需由自主改进任务写入事件流。")
teacher_events = []
for event_file in RUNS.glob("*/events.jsonl"):
    teacher_events.extend([x for x in read_jsonl(event_file) if str(x.get("event", "")).startswith("teacher_")])
if teacher_events:
    st.dataframe(list(reversed(teacher_events[-30:])), use_container_width=True, hide_index=True)
else:
    st.info("尚无教师 API 请求事件。")

with st.form("start_improvement"):
    baseline_path = st.text_input("基线检查点", value="checkpoints/susu-gpt-zero.pt")
    benchmark_path = st.text_input("独立 Benchmark JSONL", value="data/benchmark_test.jsonl")
    run_improvement = st.form_submit_button("🔬 启动教师诊断与自主改进评测")
if run_improvement:
    baseline = Path(baseline_path).expanduser()
    benchmark = Path(benchmark_path).expanduser()
    if not baseline.is_absolute():
        baseline = (ROOT / baseline).resolve()
    if not benchmark.is_absolute():
        benchmark = (ROOT / benchmark).resolve()
    if not baseline.is_file() or not benchmark.is_file():
        st.error("基线检查点或 Benchmark 文件不存在。")
    else:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-improve-" + uuid.uuid4().hex[:6]
        run_dir = RUNS / run_id
        run_dir.mkdir(parents=True)
        events_path = run_dir / "events.jsonl"
        log_path = run_dir / "process.log"
        command = [
            sys.executable, "-m", "susu_gpt_zero.self_improvement",
            "--baseline", str(baseline), "--benchmark", str(benchmark),
            "--work-dir", str(run_dir), "--events-out", str(events_path),
        ]
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        st.session_state["training_process"] = process
        (run_dir / "pid.json").write_text(json.dumps({"pid": process.pid, "mode": "improvement"}), encoding="utf-8")
        st.session_state["process_mode"] = "improvement"
        st.session_state["run_dir"] = str(run_dir)
        st.success(f"自主改进诊断已启动，PID={process.pid}")
        st.rerun()

st.divider()
st.subheader("模型版本与晋级历史")
registry = read_json(CHECKPOINTS / "versions.json", {"versions": []})
versions = registry.get("versions", [])
if versions:
    version_rows = [{
        "版本": x.get("version"), "创建时间": x.get("created_at"),
        "验证损失": x.get("metrics", {}).get("validation_loss"),
        "验证准确率": x.get("metrics", {}).get("validation_accuracy"),
        "SHA-256": x.get("sha256", "")[:16],
        "检查点": x.get("checkpoint"),
    } for x in versions]
    st.dataframe(version_rows, use_container_width=True, hide_index=True)
else:
    st.info("尚无已登记的模型版本。")

promotion_files = sorted(RUNS.glob("*/promotion-report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if promotion_files:
    for report_path in promotion_files[:10]:
        report = read_json(report_path, {})
        promoted = report.get("promoted", False)
        with st.expander(f"{'✅ 晋级' if promoted else '⛔ 未晋级'} · {report_path.parent.name}"):
            st.json(report)
            if report.get("language_changes"):
                st.write("各编程语言能力变化（Benchmark Exact Match）：")
                st.dataframe([{"语言": k, "旧准确率": v.get("baseline_accuracy"), "新准确率": v.get("candidate_accuracy"), "变化": v.get("absolute_gain")} for k, v in report["language_changes"].items()], use_container_width=True, hide_index=True)
            if report.get("language_regressions"):
                st.write("编程语言退步原因：")
                st.json(report["language_regressions"])
            if report.get("category_regressions"):
                st.write("退步原因：以下类别出现回退或缺失。")
                st.json(report["category_regressions"])
            elif promoted:
                st.write(f"进步原因：总体准确率提升 {report.get('absolute_gain', 0):.2%}，且没有超过阈值的类别退步。")
            else:
                st.write("未晋级原因：" + str(report.get("reason", "评测门槛未通过")))

st.warning("停止按钮会在当前训练步骤结束后安全停止并保存检查点；暂停/恢复是协作式控制。强制结束进程可能丢失尚未保存的最新状态。")
