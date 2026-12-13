"""Local Streamlit dashboard for monitoring training metrics."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="SuSu GPT Training Lab", layout="wide")
st.title("SuSu GPT · Training Lab")
st.caption("Random-initialization research prototype — not a general-purpose chat AI.")

root = Path.cwd()
data_dir = root / "data"
checkpoint_dir = root / "checkpoints"
metrics_files = sorted(checkpoint_dir.glob("*.metrics.jsonl")) if checkpoint_dir.exists() else []
selected = st.sidebar.selectbox("训练记录", metrics_files, format_func=lambda p: p.name) if metrics_files else None

if selected:
    rows = []
    for line in selected.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if rows:
        latest = rows[-1]
        a, b, c, d = st.columns(4)
        a.metric("训练步数", latest.get("step", 0))
        b.metric("验证损失", f"{latest.get('validation_loss', 0):.4f}")
        c.metric("验证准确率", f"{latest.get('validation_accuracy', 0):.2%}")
        d.metric("困惑度", f"{latest.get('validation_perplexity', 0):.2f}")
        st.subheader("损失曲线")
        st.line_chart({key: [row.get(key) for row in rows] for key in ("train_loss", "validation_loss")})
        st.subheader("验证准确率")
        st.line_chart({"validation_accuracy": [row.get("validation_accuracy") for row in rows]})
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("所选日志还没有可显示的评估记录。")
else:
    st.info("尚未找到训练指标。先运行训练命令，生成 checkpoints/*.metrics.jsonl。")

st.divider()
st.subheader("启动训练")
corpora = sorted(data_dir.rglob("*.txt")) if data_dir.exists() else []
if corpora:
    corpus = st.selectbox("训练语料", corpora, format_func=lambda p: str(p.relative_to(root)))
    steps = st.number_input("训练步数", min_value=10, max_value=100000, value=200, step=10)
    block = st.number_input("上下文长度", min_value=8, max_value=512, value=32, step=8)
    if st.button("复制训练命令"):
        command = f'python -m susu_gpt_zero.train --text "{corpus}" --steps {steps} --block-size {block}'
        st.code(command, language="powershell")
else:
    st.caption("把有使用权的 UTF-8 .txt 语料放入 data/ 目录后，可在这里选择。")

st.warning("教师模型输出默认不进入训练集；必须完成来源、版权、隐私和人工质量审核。")
