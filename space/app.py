import hashlib
import json
import tempfile
import threading
import zipfile
from pathlib import Path

import gradio as gr
import spaces
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

release = json.loads(Path(__file__).with_name("release.json").read_text())
base = release["base"]
revision = release["base_revision"]
github = release["github"]


def checkpoint():
    archive = hf_hub_download(release["repo"], release["archive"], revision=release["revision"])
    with open(archive, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != release["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
    with zipfile.ZipFile(archive) as bundle:
        folder = Path(tempfile.mkdtemp())
        bundle.extractall(folder)
        (config,) = folder.rglob("config.json")
        return config.parent


def load(source, **kwargs):
    return (
        AutoModelForCausalLM.from_pretrained(
            source, dtype=torch.bfloat16, use_safetensors=True, **kwargs
        )
        .eval()
        .to("cuda")
    )


tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
models = load(base, revision=revision), load(checkpoint())
defaults = GenerationConfig.from_pretrained(base, revision=revision)
settings = GenerationConfig(
    do_sample=False,
    num_beams=1,
    max_new_tokens=128,
    eos_token_id=defaults.eos_token_id,
    pad_token_id=defaults.pad_token_id,
)


@spaces.GPU(duration=45)
@torch.inference_mode()
def generate(inputs):
    inputs = inputs.to("cuda")
    start = inputs.input_ids.shape[1]
    return tuple(
        tokenizer.decode(
            model.generate(**inputs, generation_config=settings)[0, start:],
            skip_special_tokens=True,
        )
        for model in models
    )


examples = {
    "LoRA": "LoRA는 원래 가중치를 고정한 채 어떻게 가중치 변화를 표현할까?",
    "LSTM": "LSTM의 forget gate는 어떤 정보를 제어할까?",
    "ReLU": "ReLU에 -4와 7을 각각 넣으면 어떤 값이 나올까?",
    "Greedy": "Greedy decoding은 매번 다음 토큰을 어떻게 고를까?",
    "Top-k": "Top-k sampling에서 k가 5라면 어떤 토큰이 후보가 될까?",
    "LR": "경사하강법에서 학습률은 어떤 역할을 할까?",
    "BIO": "BIO 태깅에서 B와 I는 어떻게 구분할까?",
    "QLoRA": "QLoRA에서 양자화되는 가중치와 학습되는 가중치는 각각 무엇일까?",
    "PPL": "모든 토큰의 조건부 확률이 0.5라면 Perplexity는 얼마일까?",
    "MHA": "Multi-head Attention에서 여러 개의 Head를 두는 이유는 뭘까?",
    "Subword": "Subword 단위로 나누면 처음 보는 단어를 어떻게 처리할 수 있을까?",
    "Loss": "이진 분류에서 정답에 부여한 확률이 높아지면 Cross-Entropy는 어떻게 변할까?",
}
reviewed_topics = {"LoRA", "LSTM", "ReLU", "Greedy", "Top-k", "LR"}
# Only fixed demo prompts may enter this process-local cache.
saved = {}
inference_slot = threading.Lock()


def compare(question):
    question = question.strip()
    if (
        not question
        or len(question) > 1600
        or any(token in question for token in tokenizer.all_special_tokens)
    ):
        raise gr.Error("Enter a question without chat control tokens.")
    if question in saved:
        return saved[question]
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    if inputs.input_ids.shape[1] > 512:
        raise gr.Error("Please shorten the question. The chat prompt exceeds 512 tokens.")
    # Keep model access serialized. Report only observed contention, never infer
    # the ZeroGPU scheduler state from the elapsed time.
    if not inference_slot.acquire(timeout=1):
        gr.Info("Queued behind another comparison.", duration=3)
        inference_slot.acquire()
    try:
        if question in saved:
            return saved[question]
        answers = generate(inputs)
        if question in examples.values():
            saved[question] = answers
        return answers
    finally:
        inference_slot.release()


def benchmarks():
    if not release["rows"]:
        return "<p>Evaluation pending.</p>"
    charts = ""
    for name, total, single, soup in release["rows"]:
        bars = ""
        for model, count in (("K-PA", single), ("Soup", soup)):
            if not 0 <= count <= total or total <= 0:
                raise ValueError(f"Invalid scores for {name}")
            pct = count * 100 / total
            bars += f"""
            <div class="score"><span>{model}</span>
              <div class="track" aria-hidden="true"><div style="width:{pct}%"></div></div>
              <b>{pct:.1f}%</b><span>{count}/{total}</span>
            </div>"""
        charts += f"""
        <section class="{name.lower()}"><div><h3>{name}</h3>{release["descriptions"][name]}</div>
        <div>{bars}</div></section>"""
    return f"""<h2>Recorded evaluation · K-PA vs. Soup</h2>
        <p>{release["grading"]}</p>{charts}"""


css = """
html,body,.dark,gradio-app,.gradio-container {
 color-scheme:light!important;background:white!important;color:black!important;
 --body-background-fill:white!important;--background-fill-primary:white!important;
 --background-fill-secondary:white!important;--block-background-fill:white!important;
 --input-background-fill:white!important;--body-text-color:black!important;
 --body-text-color-subdued:black!important;--input-text-color:black!important}
body .gradio-container {max-width:964px!important;margin:auto!important;padding:0!important}
.gradio-container * {font-family:system-ui,"Apple SD Gothic Neo",sans-serif!important;
 color:black!important;box-shadow:none!important;transition:none!important}
.gradio-container :is(.block,.form,.html-container) {padding:0!important;border:none!important;
 background:white!important}
.gradio-container :is(h1,h2,h3,p) {margin:0!important;line-height:1.45!important}
#intro h1 span {font-size:19px;font-weight:450;letter-spacing:-.4px;color:#525252!important}
#intro h1 {font-size:29px!important;letter-spacing:-.9px;margin-bottom:4px!important}
#intro p {font-size:15px}
#composer {border:1px solid #999;border-radius:18px;padding:7px 8px 7px 13px;
 align-items:center;gap:8px}
#composer:focus-within {outline:1px solid black}
.gradio-container textarea {background:white!important;border:none!important;padding:4px!important;
 font-size:16px!important;line-height:1.65!important;resize:none}
.gradio-container textarea::placeholder {color:black!important;opacity:.62!important}
#composer #compare {background:#101010!important;color:white!important;opacity:1!important;
 border:0;border-radius:24px;font-size:14px;min-height:42px;cursor:pointer}
#composer #compare:hover {background:#333!important}
#composer:has(textarea:placeholder-shown) #compare:not(:disabled) {
 background:#e7e7e7!important;color:#555!important}
#composer #compare:disabled {cursor:wait}
#selection p {font-size:13px!important;color:#555!important}
#examples {gap:6px;margin-top:-4px;padding-bottom:13px;border-bottom:1px solid #ddd;
 display:grid!important;grid-template-columns:repeat(6,minmax(0,1fr))}
#examples button {background:white!important;border:1px solid #d4d4d4!important;
 border-radius:16px;font-size:14px;line-height:1.45;font-weight:450;cursor:pointer;
 text-align:center;justify-content:center;white-space:nowrap;width:100%!important;
 padding:6px 11px;flex:0 0 auto!important;min-width:0!important}
#examples button:not(:disabled):is(:hover,:focus-visible) {
 background:#f5f5f5!important;border-color:#888!important}
.gradio-container button:focus-visible {outline:2px solid black!important;outline-offset:2px}
#submitted:has(p:empty) {display:none!important}
#submitted p {font-size:14px;overflow-wrap:anywhere}
#answers {gap:0;margin:6px 0 0}
#original,#tuned {gap:10px;min-height:140px;padding:4px 28px 4px 0}
#tuned {border-left:1px solid #d2d2d2;padding:4px 0 4px 28px}
#answers header {display:flex;justify-content:space-between;align-items:center;gap:6px}
#answers h2 {font-size:22px!important;letter-spacing:-.6px}
#answers small {font-size:13px;color:#555!important}
#answers textarea {padding:0!important;overflow-wrap:anywhere;font-size:18px!important;
 line-height:1.75!important}
#answers:has(output[data-state="Processing"]) .form,
#answers:has(output[data-state="Processing"]) textarea {display:none!important}
#answers .skeleton {display:none}
#answers:has(output[data-state="Processing"]) .skeleton {display:block;padding-top:14px}
.skeleton i {display:block;height:10px;margin-bottom:12px;border-radius:4px;
 background:#e2e4e6;width:96%}
.skeleton i:nth-child(2) {width:84%}
.skeleton i:last-child {width:57%}
@media(prefers-reduced-motion:no-preference){
 .skeleton i {animation:breath 1.4s ease-in-out infinite alternate}
 @keyframes breath {to {opacity:.45}}
}
#answers output {display:flex;align-items:center;gap:6px;font-size:13px}
#answers output[data-elapsed]::after {content:attr(data-elapsed);
 font-variant-numeric:tabular-nums;white-space:nowrap}
#answers header {flex-wrap:wrap}
#answers small {display:block;margin-top:2px}
#answers output:before {content:"";width:8px;height:8px;border-radius:50%;background:#aaa}
#answers output[data-state="Processing"]:before {display:none}
#answers output[data-state="Complete"]:before {background:#087960}
#answers output[data-state="Failed"]:before {background:#b91c1c}
#note p,#results p,#results section,#results nav {font-size:14px!important;line-height:1.55}
#note p {font-size:13px!important;color:#585858!important}
#note {margin-top:-7px}
#results {margin-top:7px}
#results h2 {font-size:22px!important;letter-spacing:-.5px;margin-bottom:5px!important}
#results section {display:grid;grid-template-columns:38% 1fr;gap:18px;
 align-items:center;padding:13px 0;border-bottom:1px solid #ddd}
#results h3 {font-size:16px!important;margin-bottom:3px!important}
.score {display:grid;grid-template-columns:51px 1fr 51px 78px;align-items:center;
 gap:7px;font-variant-numeric:tabular-nums;text-align:right}
.score+.score {margin-top:5px}
.score span:first-child {text-align:left}
.track {background:#d5d9dd;height:11px;border-radius:3px;overflow:hidden}
.track div {background:#505967;height:100%}
.claude .track div {background:#eaa578}
.claude .score+.score .track div {background:#ce551c}
.codex .track div {background:#91b6e8}
.codex .score+.score .track div {background:#2868c7}
#results nav {display:flex;flex-wrap:wrap;gap:18px;margin-top:16px}
#results nav a {font:inherit!important;font-weight:550!important;text-decoration:none!important}
#results nav a:hover {text-decoration:underline!important;text-underline-offset:3px}
#results .limits {margin-top:13px!important}
@media(max-width:740px){
 body .gradio-container main.app.fillable {padding:16px!important}
 #results section {grid-template-columns:1fr;gap:12px}
 #intro {padding-top:44px!important}
 #composer textarea {min-height:64px!important}
 @supports (field-sizing:content) {
  #composer textarea {field-sizing:content;height:auto!important;min-height:34px!important;
   max-height:170px!important}
 }
 #examples {grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}
 #examples button {font-size:clamp(11px,3.25vw,14px);padding:8px 0}
 #composer textarea {font-size:15px!important}
 #compare {margin-left:auto}
 #answers {flex-direction:column;margin:6px 0}
 #answers :is(#original,#tuned) {padding:8px 0;min-height:126px;gap:8px;
 width:100%!important;min-width:0!important;flex:auto!important}
 #answers #tuned {border-left:0;border-top:1px solid #ddd;padding-top:20px}
 .score {gap:6px;font-size:13px;grid-template-columns:46px 1fr 46px 70px}
}
"""


def state_js(state):
    return f"""(submitted) => {{
        const panel = document.querySelector('#answers');
        const running = '{state}' === 'Processing';
        const button = document.querySelector('#compare');
        button.textContent = running ? 'Comparing…' : 'Compare';
        panel.setAttribute('aria-busy', String(running));
        const caption = document.querySelector('#submitted p');
        if (running) panel.pendingQuestion = submitted.trim();
        if ('{state}' === 'Complete') panel.lastQuestion = panel.pendingQuestion;
        const source = running ? panel.pendingQuestion : panel.lastQuestion;
        caption.textContent = source ? (running ? 'Comparing · ' : 'Results for · ') + source : '';
        clearInterval(panel.elapsedTimer);
        const indicators = panel.querySelectorAll('output');
        indicators.forEach(el => {{
            delete el.dataset.elapsed;
            el.dataset.state = el.textContent = '{state}';
        }});
        if ('{state}' === 'Processing') {{
            const start = performance.now();
            const pad = n => String(n).padStart(2, '0');
            const tick = () => {{
                if (!panel.isConnected) return clearInterval(panel.elapsedTimer);
                const seconds = Math.floor((performance.now() - start) / 1000);
                const time = pad(Math.floor(seconds / 60)) + ':' + pad(seconds % 60);
                indicators.forEach(el => el.dataset.elapsed = time);
            }};
            tick();
            panel.elapsedTimer = setInterval(tick, 1000);
        }}
        document.querySelectorAll('#examples button, #compare').forEach(el =>
            el.disabled = {json.dumps(state == "Processing")});
        document.querySelector('#composer textarea').readOnly = running;
        document.querySelector('#composer').inert = running;
    }}"""


with gr.Blocks(title="K-TIDE · Model comparison", analytics_enabled=False) as demo:
    gr.HTML(
        """
        <h1>K-TIDE <span>· Model comparison</span></h1>
        <p>Compare Qwen and K-TIDE Soup on Korean NLP and ML questions. GPU queues can delay results.</p>
    """,
        elem_id="intro",
    )
    with gr.Row(elem_id="composer"):
        question = gr.Textbox(
            label="Question",
            value=next(iter(examples.values())),
            show_label=False,
            placeholder="Ask in Korean…",
            lines=1,
            max_lines=6,
            scale=5,
            min_width=132,
            container=False,
        )
        button = gr.Button("Compare", elem_id="compare", scale=0, min_width=114)
    gr.HTML(
        "<p>Choose a topic or write your own question. * New prompts awaiting review.</p>",
        elem_id="selection",
    )
    with gr.Row(elem_id="examples"):
        prompts = [
            gr.Button(topic if topic in reviewed_topics else topic + "*", min_width=0)
            for topic in examples
        ]
    gr.HTML('<p aria-live="polite"></p>', elem_id="submitted")
    with gr.Row(elem_id="answers"):
        outputs = []
        family = release["base"].split("/")[-1]
        for key, name, detail in (
            ("original", "Original Qwen", f"{family} · Base"),
            ("tuned", "K-TIDE", f"{family} · {release['label']}"),
        ):
            with gr.Column(elem_id=key, min_width=275):
                gr.HTML(f"""<header><h2>{name}</h2>
                    <output aria-live="polite">Ready</output></header><small>{detail}</small>
                    <div class="skeleton" aria-hidden="true"><i></i><i></i><i></i></div>""")
                outputs.append(
                    gr.Textbox(
                        label=name,
                        show_label=False,
                        lines=2,
                        max_lines=18,
                        interactive=False,
                        container=False,
                        placeholder=f"{name}’s answer will appear here.",
                    )
                )
    # Editing a draft must never write to the last completed comparison.
    for prompt, text in zip(prompts, examples.values(), strict=True):
        prompt.click(
            None,
            outputs=question,
            js=f"() => [{json.dumps(text)}]",
            queue=False,
            api_name=False,
        )
    start = state_js("Processing")
    request = button.click(
        compare,
        question,
        outputs,
        api_name="compare",
        concurrency_limit=12,
        js=f"(q) => {{ ({start})(q); return [q]; }}",
        show_progress="hidden",
    )
    request.success(None, js=state_js("Complete"), queue=False, api_name=False)
    request.failure(None, js=state_js("Failed"), queue=False, api_name=False)
    gr.HTML(
        """<p lang="ko">K-TIDE의 답변 목표는 <strong>공백 기준 40어절 이하</strong>입니다.
        범위를 벗어난 답변도 그대로 표시합니다.</p>
        <p>Identical prompt and chat template · BF16 · Greedy decoding ·
        128 new tokens maximum · Preset answers may be cached</p>""",
        elem_id="note",
    )
    gr.HTML(
        benchmarks()
        + f"""
        <p class="limits"><strong>Dev3 sealed</strong> · {release["validation"]}</p>
        <p>These tests cover a narrow domain. Answers may contain errors or stop mid-sentence.</p>
        <nav><a target="_blank" rel="noopener noreferrer" href="{github}">GitHub</a>
        <a target="_blank" rel="noopener noreferrer" href="https://huggingface.co/{release["repo"]}">
            K-TIDE model</a>
        <a target="_blank" rel="noopener noreferrer" href="https://huggingface.co/datasets/HunBot/K-TIDE-Dataset">Run records</a>
        <a target="_blank" rel="noopener noreferrer" href="https://huggingface.co/{base}">
            Original Qwen</a></nav>
    """,
        elem_id="results",
    )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(css=css, footer_links=[])
