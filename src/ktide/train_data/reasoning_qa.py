# ruff: noqa: E501  (Korean prompt text is kept on one line per instruction)
"""Reasoning-type QA (assignment v1.7): the thinking types the v1.4-v1.6 data barely covers.

Why (2026-12-11 audit of the 9,153 training rows and two user-written diagnostic sets):
the model is good at the question types it saw and poor at the rest. Counterfactual
("what if") questions are 0.4% of the rows, applied/scenario questions 2%, comparisons 2%,
three-concept questions 0%. Yes/no answers are 63% "아니다", and on true statements the model
said "아니다" 3 times out of 5. See docs/progress/reasoning_augmentation_v1_7.md.

Stages (each writes under data_private/train/assignment_v1_7_reason/ and never overwrites):

    coverage   Teacher reads each lecture PDF (page text) next to the 199 CKU concept names and
               lists concepts the lecture explains that have no card. -> coverage/*.json
    generate   Teacher writes QA per concept from the CKU card, the cited lecture pages and the
               related concepts, with fixed quotas per thinking type. -> gen/*.json
    pairs      Teacher writes the true minimal-pair partner of existing false claims. -> pairs/*.json
    verify     A second model (Codex) checks each QA against the same card and pages. -> verify/*.json
    build      Rule checks, eval-isolation guards, dedupe, calculation rows -> qa.jsonl

The teacher never sees any evaluation question (Dev, test, Gold, Basic, Challenge).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ktide.judge import call_claude_batch, call_codex
from ktide.train_data.assignment_qa import PRIVATE

OUT = PRIVATE / "train" / "assignment_v1_7_reason"
CKU = PRIVATE / "knowledge" / "cku_v3_1.jsonl"
CONCEPT_MAP = PRIVATE / "knowledge" / "concept_map.json"
LECTURES = Path("NLP")
# exact duplicate of "2026-Transformer사전학습.pdf" (data_private/audit/inventory.json)
SKIP_FILES = {"2026-Transformer사전학습 (1).pdf"}
PAGES_PER_CALL = 30


def lecture_pages(pdf: Path) -> list[str]:
    raw = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True,
                         text=True, check=True).stdout
    return [re.sub(r"[ \t]+", " ", p).strip() for p in raw.split("\f")]


def lecture_files() -> list[Path]:
    return sorted(p for p in LECTURES.glob("*.pdf") if p.name not in SKIP_FILES)


def cards() -> dict[str, dict]:
    return {c["concept_id"]: c for c in map(json.loads, CKU.read_text(encoding="utf-8").splitlines()) if c}


def concept_names() -> dict[str, dict]:
    return {c["concept_id"]: c for c in json.loads(CONCEPT_MAP.read_text(encoding="utf-8"))["concepts"]}


# ---------------------------------------------------------------- coverage

COVERAGE_PROMPT = """당신은 대학 NLP 강의 자료를 분석하는 조교입니다.
아래는 강의 PDF 한 개의 페이지별 텍스트와, 이미 정리된 개념 목록(개념 ID: 영어 명칭 / 한국어 명칭)입니다.

할 일: 이 강의 페이지들이 **실제로 설명하는**(정의, 원리, 비교, 장단점, 예시 중 하나 이상을 제시하는) 개념 가운데 목록에 없는 것을 찾으세요.
- 목록의 개념과 이름만 다르고 같은 개념이면 제외합니다(별칭, 약어, 한국어/영어 표기 차이 포함).
- 단순히 이름만 언급되거나, 코드 변수명·라이브러리 함수명·인물·데이터셋 이름이면 제외합니다.
- 목록 개념의 세부 측면(예: 어떤 개념의 한계 하나)은 새 개념이 아니라 "aspect"로 따로 적습니다.
- 강의 텍스트에 근거가 있는 내용만 적습니다. 추측하지 않습니다.

출력은 마크다운 없이 순수 JSON 객체만:
{"new_concepts": [{"canonical_term": "영어 명칭", "ko_name": "한국어 명칭", "pages": [페이지 번호], "summary_ko": "강의가 설명하는 내용 한 문장", "related_ids": ["목록의 관련 개념 ID"]}],
 "aspects": [{"concept_id": "목록의 개념 ID", "pages": [페이지 번호], "aspect_ko": "강의가 설명하지만 흔히 놓치는 측면 한 문장"}]}

[개념 목록]
{concepts}

[강의 파일] {file}
{pages}
"""


def concept_list_text(names: dict) -> str:
    return "\n".join(f"{cid}: {m['canonical_term']} / {m.get('ko_name') or '-'}" for cid, m in sorted(names.items()))


def coverage(model: str, workers: int) -> None:
    out = OUT / "coverage"
    out.mkdir(parents=True, exist_ok=True)
    names = concept_names()
    listing = concept_list_text(names)
    jobs = []
    for pdf in lecture_files():
        pages = lecture_pages(pdf)
        for start in range(0, len(pages), PAGES_PER_CALL):
            dest = out / f"{pdf.stem}__p{start + 1:03d}.json"
            if dest.exists():
                continue
            body = "\n\n".join(f"[page {start + i + 1}]\n{t}" for i, t in enumerate(pages[start:start + PAGES_PER_CALL]) if t)
            if len(body) < 200:
                continue
            jobs.append((dest, pdf, COVERAGE_PROMPT.replace("{concepts}", listing)
                         .replace("{file}", f"NLP/{pdf.name}").replace("{pages}", body)))

    def run(job):
        dest, pdf, prompt = job
        raw = call_claude_batch(prompt, model, "high")
        try:
            text = raw["text"].strip()
            m = re.search(r"\{.*\}", text, re.S)
            data = json.loads(m.group(0)) if m else None
        except (json.JSONDecodeError, AttributeError):
            data = None
        if data is None:
            print("unparsed:", dest.name, raw.get("stderr_tail", "")[-300:])
            return
        data["file"] = f"NLP/{pdf.name}"
        data["teacher"] = {"tool": "claude-code", "model": model, "effort": "high"}
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok", dest.name, len(data.get("new_concepts", [])), "new,", len(data.get("aspects", [])), "aspects")

    print(len(jobs), "coverage calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, jobs))


# ---------------------------------------------------------------- generate

# per concept; judge_pair is one true/false minimal pair (2 rows). 16 rows per concept.
QUOTA = [("why", 3), ("compare", 3), ("what_if", 2), ("limit", 2), ("apply", 2),
         ("synthesis", 1), ("formula", 1), ("judge_pair", 1)]
# concepts found by the coverage sweep have no rows yet, so they also get one definition row
QUOTA_NEW = [("definition", 1), ("why", 2), ("compare", 1), ("what_if", 1), ("limit", 1), ("apply", 1),
             ("judge_pair", 1)]
TYPE_GUIDE = {
    "definition": "정의(새 개념): 무엇인지와 핵심 특징 하나를 함께 묻는다. 답은 정의로 끝낸다.",
    "why": "이유·인과: 왜 그런 설계·현상·선택인가. 답은 원인 → 결과 순서로 연결한다.",
    "compare": "비교(2개념): 이 개념과 [관련 개념] 하나를 비교한다. 무엇을 기준으로 다른지(입력, 목적, 계산 방식, 결과 등)를 밝히고 양쪽을 모두 말한다.",
    "what_if": "가정·반사실: 구성 요소를 없애거나, 값을 키우거나 줄이거나, 조건을 바꾸면 어떻게 되는가. 답은 바뀐 조건 → 결과 → 이유를 말한다.",
    "limit": "반례·한계·예외: 언제 실패하거나 성립하지 않는가, 어떤 입력에서 깨지는가. 막연한 단점 나열이 아니라 구체적인 경우와 이유를 말한다.",
    "apply": "응용·상황(2~3개념): 짧은 상황(과제, 데이터, 증상)을 제시하고 어떤 방법·개념을 왜 쓰는지, 무엇이 문제인지 묻는다. 답은 상황의 조건을 근거로 결론을 낸다.",
    "synthesis": "종합(3개념): 이 개념과 [관련 개념] 두 개를 한 흐름으로 연결한다(예: A의 출력이 B의 입력이 되고 C가 그 결과를 평가). 세 개념이 모두 답에 필요해야 한다.",
    "formula": "수식의 의미(계산 없음): 수식의 각 항, 분모·정규화·log·제곱근 등이 왜 그 형태인지, 무엇을 뜻하는지 묻는다. 숫자 계산은 시키지 않는다. 카드에 수식이 없으면 대신 작동 원리의 단계 하나가 왜 필요한지 묻는다.",
    "judge_pair": "판단 Minimal Pair: 같은 사실에 대한 참 명제 하나와, 그중 한 부분(방향, 대상, 조건, 크기 관계)만 바꾼 거짓 명제 하나를 만든다. 둘 다 '~인가?' 같은 예/아니오 질문이다. 참이면 답은 '그렇다.'로, 거짓이면 '아니다.'로 시작하고, 두 답의 근거 문장은 같은 사실을 일관되게 설명한다. 흔한 오해를 거짓 명제로 쓰면 좋다.",
}
# the most frequent question endings in v1.4-v1.6 (audit 2026-12-11): avoid repeating them
OVERUSED_ENDINGS = ["수 있는가?", "문제가 생기는가?", "한 가지는?", "이유는 무엇인가?", "어떻게 작동하는가?",
                    "한계는 무엇인가?", "어떻게 되는가?", "무엇이 좋은가?", "어떻게 동작하는가?", "왜 쓰는가?",
                    "한계가 있는가?", "어떻게 계산하는가?"]

GEN_PROMPT = """당신은 대학 NLP 과목의 출제·해설 담당자입니다. 아래 [지식 카드], [강의 페이지], [관련 개념]만 근거로, 처음 보는 질문에도 개념을 연결해 답할 수 있게 하는 학습용 질문·답을 만드세요.

[만들 항목] (유형별 개수)
{quota}

[유형 설명]
{guide}

[질문 규칙]
- 단순 정의나 "X는 무엇인가?" 재서술은 만들지 않습니다.
- 질문 형태와 어미를 다양하게 씁니다(상황 제시 후 질문, "~라면", "~하지 않으면", "~와 달리", "~인데도" 등). 다음 어미는 쓰지 마세요: {endings}
- 각 질문은 한두 문장이고 물음표(?)로 끝납니다. 질문끼리 같은 틀을 반복하지 않습니다.
- 계산 문제를 만들지 않습니다(수식의 의미를 묻는 것은 됩니다).
- 같은 예시·수치·상황을 여러 항목에서 반복하지 않습니다. 강의 예시의 숫자를 그대로 옮기기보다 원리를 묻습니다.

[답 규칙]
- 한국어 평서형 "~다."로 1~2문장, 20~30어절(최대 35어절). 결론을 먼저 쓰고 근거를 붙입니다.
- 전문 용어는 영어 원어로 씁니다: {terms}. 학습, 모델, 데이터, 문장, 단어, 확률 같은 일상어는 한국어로 씁니다.
- "강의", "슬라이드", "그림", "교재", "위 내용" 같은 출처 언급을 하지 않습니다.
- 근거 자료에 없는 사실을 지어내지 않습니다. 근거가 부족한 유형은 개수를 줄여도 됩니다.

출력은 마크다운 없이 순수 JSON 배열만:
[{"type": "why", "concepts": ["사용한 개념 ID들"], "question": "...", "answer": "..."},
 {"type": "judge_pair", "pair": "true", "concepts": [...], "question": "...", "answer": "그렇다. ..."},
 {"type": "judge_pair", "pair": "false", "concepts": [...], "question": "...", "answer": "아니다. ..."}]

[지식 카드] {cid}
{card}

[강의 페이지]
{pages}

[관련 개념] (ID: 명칭 — 핵심)
{related}
{aspects}"""


def card_text(c: dict) -> str:
    keep = ["core_answer_ko", "definition_ko", "mechanism_ko", "purpose_ko", "limitations_ko",
            "misconceptions_ko", "contrast_with", "formula"]
    return json.dumps({k: c.get(k) for k in keep if c.get(k)}, ensure_ascii=False, indent=0)


def card_pages(c: dict) -> list[tuple[str, int]]:
    out = []
    for s in c.get("sources", {}).get("lecture", []) + ((c.get("lecture_alignment") or {}).get("difference_sources") or []):
        key = (s["file"], s["page"])
        if key not in out and s["file"].startswith("NLP/") and Path(s["file"]).name not in SKIP_FILES:
            out.append(key)
    return out


_PAGE_CACHE: dict[str, list[str]] = {}


def page_text(file: str, page: int, limit: int = 1500) -> str:
    if file not in _PAGE_CACHE:
        _PAGE_CACHE[file] = lecture_pages(Path(file))
    pages = _PAGE_CACHE[file]
    return pages[page - 1][:limit] if 0 < page <= len(pages) else ""


def related_ids(cid: str, cs: dict, names: dict, page_index: dict) -> list[str]:
    c = cs[cid]
    out = [x["concept_id"] for x in c.get("contrast_with") or [] if x.get("concept_id") in cs]
    m = names.get(cid, {})
    out += [x for x in (m.get("related_ids") or []) + [m.get("parent_id")] if x in cs]
    co = {}
    for f, pg in card_pages(c):
        for d in (0, -1, 1, -2, 2):  # same page first, then neighbouring pages of the same file
            for other in page_index.get((f, pg + d), ()):
                if other != cid:
                    co[other] = co.get(other, 0) + (3 if d == 0 else 1)
    out += [x for x, _ in sorted(co.items(), key=lambda t: -t[1])]
    # fallback when the card cites few pages: concepts of the same domain, those sharing a
    # lecture file first
    files = {f for f, _ in card_pages(c)}
    dom = m.get("domain")
    same = [x for x in sorted(cs) if x != cid and names.get(x, {}).get("domain") == dom]
    out += sorted(same, key=lambda x: -len(files & {f for f, _ in card_pages(cs[x])}))
    seen, uniq = {cid}, []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq[:6]


def gen_prompt(cid: str, cs: dict, names: dict, page_index: dict, aspects: dict) -> str:
    c = cs[cid]
    plan = QUOTA_NEW if c.get("_new") else QUOTA
    rel = related_ids(cid, cs, names, page_index)
    terms = "; ".join(f"{names[x]['canonical_term']}" + (f"(한국어 '{names[x]['ko_name']}' 대신)" if names[x].get("ko_name") else "")
                      for x in [cid, *rel] if x in names)
    pages = "\n\n".join(f"[{f} p.{p}]\n{page_text(f, p)}" for f, p in card_pages(c)[:5]) or "(없음)"
    related = "\n".join(f"{x}: {names[x]['canonical_term']} — {cs[x].get('core_answer_ko', '')}" for x in rel)
    asp = aspects.get(cid)
    asp_text = ("\n[강의가 다루는 추가 측면]\n" + "\n".join(f"- {a}" for a in asp)) if asp else ""
    quota = "\n".join(f"- {t}: {n}{'쌍(2개 항목)' if t == 'judge_pair' else '개'}" for t, n in plan)
    guide = "\n".join(f"- {t}: {TYPE_GUIDE[t]}" for t, _ in plan)
    prompt = GEN_PROMPT if not c.get("_new") else GEN_PROMPT.replace(
        '- 단순 정의나 "X는 무엇인가?" 재서술은 만들지 않습니다.', "- definition 항목 하나를 빼고는 단순 정의를 묻지 않습니다.")
    return (prompt.replace("{quota}", quota).replace("{guide}", guide)
            .replace("{endings}", ", ".join(f'"{e}"' for e in OVERUSED_ENDINGS)).replace("{terms}", terms)
            .replace("{cid}", cid).replace("{card}", card_text(c)).replace("{pages}", pages)
            .replace("{related}", related or "(없음)").replace("{aspects}", asp_text))


def new_cards() -> dict[str, dict]:
    """Cards for the concepts added by the coverage sweep (consolidated by the teacher)."""
    f = OUT / "coverage_consolidated.json"
    if not f.exists():
        return {}
    names = concept_names()
    out = {}
    for c in json.loads(f.read_text(encoding="utf-8"))["new_concepts"]:
        rel = [x for x in c.get("related_ids", []) if x in names]
        dom = names[rel[0]]["domain"] if rel else None
        out[c["concept_id"]] = {
            "concept_id": c["concept_id"], "_new": True, "provenance": "llm_teacher",
            "core_answer_ko": c["definition_ko"], "definition_ko": c["definition_ko"],
            "mechanism_ko": " ".join(c.get("facts_ko", [])), "contrast_with": [],
            "sources": {"lecture": c.get("sources", [])},
            "_names": {"concept_id": c["concept_id"], "canonical_term": c["canonical_term"],
                       "ko_name": c.get("ko_name"), "domain": dom, "related_ids": rel, "parent_id": None},
        }
    return out


def load_aspects() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    f = OUT / "coverage_consolidated.json"
    if f.exists():
        for a in json.loads(f.read_text(encoding="utf-8")).get("aspects", []):
            out.setdefault(a.get("concept_id"), []).append(a.get("aspect_ko", ""))
    for f in sorted((OUT / "coverage").glob("*.json")):
        for a in json.loads(f.read_text(encoding="utf-8")).get("aspects", []):
            out.setdefault(a.get("concept_id"), []).append(a.get("aspect_ko", ""))
    return out


def page_index_of(cs: dict) -> dict:
    idx: dict = {}
    for cid, c in cs.items():
        for key in card_pages(c):
            idx.setdefault(key, set()).add(cid)
    return idx


def generate(model: str, workers: int, only: list[str] | None, extra_cards: dict | None = None) -> None:
    from ktide.judge import extract_json_array

    out = OUT / "gen"
    out.mkdir(parents=True, exist_ok=True)
    cs = cards() | (extra_cards or {})
    names = concept_names() | {k: v["_names"] for k, v in (extra_cards or {}).items()}
    idx, aspects = page_index_of(cs), load_aspects()
    todo = [c for c in (only or sorted(cs)) if not (out / f"{c}.json").exists()]

    def run(cid):
        prompt = gen_prompt(cid, cs, names, idx, aspects)
        raw = call_claude_batch(prompt, model, "high")
        try:
            items = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            print("unparsed:", cid, raw.get("stderr_tail", "")[-200:])
            return
        rec = {"concept_id": cid, "teacher": {"tool": "claude-code", "model": model, "effort": "high"},
               "related": related_ids(cid, cs, names, idx), "items": items}
        (out / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok", cid, len(items))

    print(len(todo), "concepts to generate")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, todo))


# ---------------------------------------------------------------- pairs (true partners)

TRAIN_FILES = ["assignment_v1_4/qa.jsonl", "assignment_v1_4/extra.jsonl", "assignment_v1_4_cov/qa.jsonl",
               "assignment_v1_5_matrix/qa.jsonl", "assignment_v1_6_jc/qa.jsonl"]
NO = re.compile(r"\s*(아니다|아니요|그렇지 않다)")
YES = re.compile(r"\s*(그렇다|맞다|예[.,])")


def train_rows() -> list[dict]:
    out = []
    for f in TRAIN_FILES:
        for line in (PRIVATE / "train" / f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


PAIR_PROMPT = """당신은 NLP 과목의 출제자입니다. 아래 각 항목은 거짓 명제를 묻는 예/아니오 질문과 "아니다."로 시작하는 답입니다.
각 항목마다, 원래 질문에서 **한 부분만** 바꿔 참이 되는 예/아니오 질문(Minimal Pair의 짝)을 만들고, "그렇다."로 시작하는 답을 쓰세요.

규칙:
- 새 질문은 원래 질문과 같은 틀을 유지하고, 거짓이었던 부분(방향, 대상, 조건, 크기 관계 등)만 참이 되게 고칩니다. 물음표로 끝납니다.
- 답은 "그렇다."로 시작하고, 원래 답의 근거와 **같은 사실**을 일관되게 설명합니다. 한국어 평서형 1~2문장, 15~30어절.
- 전문 용어는 원래 답처럼 영어 원어로 씁니다. 근거에 없는 사실을 지어내지 않습니다.
- 참으로 바꿀 자연스러운 방법이 없으면 그 항목은 건너뜁니다.

출력은 마크다운 없이 순수 JSON 배열만:
[{"id": "원래 id", "question": "...", "answer": "그렇다. ..."}]

항목:
"""


def pairs(model: str, workers: int, n: int = 400, batch: int = 20) -> None:
    import random

    from ktide.judge import extract_json_array

    out = OUT / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    seen, claims = set(), []
    for r in train_rows():
        a = r.get("answer_preserved_ko", "")
        if NO.match(a) and a not in seen:
            seen.add(a)
            claims.append({"id": r["qa_id"], "concept_id": r.get("concept_id"), "q": r["question_ko"], "a": a})
    # spread over concepts: round-robin over concepts in a seeded order
    rng = random.Random(7)
    rng.shuffle(claims)
    by: dict = {}
    for c in claims:
        by.setdefault(c["concept_id"], []).append(c)
    pick = []
    while len(pick) < n and any(by.values()):
        for k in list(by):
            if by[k] and len(pick) < n:
                pick.append(by[k].pop())
    chunks = [pick[i:i + batch] for i in range(0, len(pick), batch)]

    def run(args):
        k, chunk = args
        dest = out / f"chunk_{k:03d}.json"
        if dest.exists():
            return
        body = "\n\n".join(f"[id] {c['id']}\n[질문] {c['q']}\n[답] {c['a']}" for c in chunk)
        raw = call_claude_batch(PAIR_PROMPT + body, model, "high")
        try:
            items = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            print("unparsed chunk", k)
            return
        src = {c["id"]: c for c in chunk}
        rec = {"teacher": {"tool": "claude-code", "model": model, "effort": "high"},
               "items": [x | {"source": src[x["id"]]} for x in items if x.get("id") in src]}
        dest.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok chunk", k, len(rec["items"]))

    print(len(claims), "unique false claims;", len(pick), "picked;", len(chunks), "calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, enumerate(chunks)))


# ---------------------------------------------------------------- verify (second model)

VERIFY_PROMPT = """당신은 NLP 과목의 검토자입니다. 아래 [근거]만 기준으로, 각 학습용 질문·답이 학술적으로 정확한지 검토하세요.

판정:
- ok: 질문이 명확하고, 답이 질문에 직접 답하며, 근거와 일반적인 NLP 지식에 비추어 틀린 내용이 없다.
- fix: 답의 결론은 맞지만 사소한 오류·과장·누락이 있다. fixed_answer에 고친 답을 쓴다(같은 형식, 한국어 평서형, 35어절 이하, 전문 용어는 영어 원어).
- reject: 답의 핵심이 틀렸거나, 질문이 모호하거나 전제가 틀렸거나, 답이 질문과 어긋난다. 예/아니오 질문에서 결론(그렇다/아니다)이 틀린 경우도 reject.

출력은 마크다운 없이 순수 JSON 배열만:
[{"idx": 번호, "verdict": "ok|fix|reject", "fixed_answer": "fix일 때만", "reason": "한 문장"}]

[근거]
{evidence}

[검토 항목]
{items}
"""


TRUTH_PROMPT = """당신은 NLP 과목의 출제자입니다. 아래 각 개념마다, 답이 "그렇다."인 예/아니오 질문을 {k}개씩 만드세요.

목적: 학습 데이터의 예/아니오 질문은 거짓 명제(답 "아니다.")가 많아, 모델이 참인 명제까지 "아니다."로 답하는 경향이 있습니다.
그래서 **참이지만 언뜻 틀려 보이거나, 학생들이 흔히 부정하는 명제**를 묻습니다.

규칙:
- 명제는 아래 근거로 확인되는 참이어야 합니다. 조건이 있어야 참이면 그 조건을 질문에 명시합니다. 근거에 없는 사실을 지어내지 않습니다.
- 반직관적인 참, 경계 사례에서의 참, 흔한 오해의 반대편, 두 개념 사이의 관계에 대한 참 등 다양하게. 한 개념의 질문끼리 같은 내용을 반복하지 않습니다.
- 질문 끝맺음을 다양하게(~인가?, ~할 수 있는가?, ~가 맞는가?, ~라고 볼 수 있는가?, ~되는가? 등). 물음표로 끝납니다.
- 답은 "그렇다."로 시작하고 이유를 한국어 평서형 1~2문장으로, 전체 15~30어절. 결론을 뒤집는 "하지만 아니다" 식 답은 쓰지 않습니다.
- 전문 용어는 영어 원어(Tokenization, Embedding, Attention 등). "강의/슬라이드/교재"를 언급하지 않습니다.

출력은 마크다운 없이 순수 JSON 배열만:
[{"concept_id": "...", "question": "...", "answer": "그렇다. ..."}]

개념과 근거:
"""


def truths(model: str, workers: int, n: int = 400, k: int = 2, batch: int = 5) -> None:
    """Independent true claims (answer "그렇다.") for the concepts with the most "아니다." rows, to bring
    the yes/no ratio of all training data toward 50:50 (minimal-pair partners alone ran short)."""
    import collections

    from ktide.judge import extract_json_array

    out = OUT / "truths"
    out.mkdir(parents=True, exist_ok=True)
    cs = cards()
    no = collections.Counter(r.get("concept_id") for r in train_rows() if NO.match(r.get("answer_preserved_ko", "")))
    cids = [c for c, _ in no.most_common() if c in cs][: n // k]
    chunks = [cids[i:i + batch] for i in range(0, len(cids), batch)]

    def run(args):
        j, chunk = args
        dest = out / f"chunk_{j:03d}.json"
        if dest.exists():
            return
        body = "\n\n".join(f"[{c}] {card_text(cs[c])}" for c in chunk)
        raw = call_claude_batch(TRUTH_PROMPT.replace("{k}", str(k)) + body, model, "high")
        try:
            items = [x for x in extract_json_array(raw["text"]) if x.get("concept_id") in chunk]
        except (ValueError, json.JSONDecodeError):
            print("unparsed chunk", j)
            return
        dest.write_text(json.dumps({"teacher": {"tool": "claude-code", "model": model, "effort": "high"},
                                    "concepts": chunk, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok chunk", j, len(items))

    print(len(cids), "concepts,", len(chunks), "calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, enumerate(chunks)))


def verify(model: str, workers: int, reasoning: str) -> None:
    from ktide.judge import extract_json_array

    out = OUT / "verify"
    out.mkdir(parents=True, exist_ok=True)
    cs = cards() | new_cards()
    jobs = []
    for f in sorted((OUT / "gen").glob("*.json")):
        dest = out / f"gen__{f.stem}.json"
        if dest.exists():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        cid = rec["concept_id"]
        ids = [cid, *rec.get("related", [])]
        ev = "\n".join(f"[{x}] {card_text(cs[x])}" for x in ids[:4] if x in cs)
        ev += "\n" + "\n".join(f"[{f_} p.{p}] {page_text(f_, p, 1200)}" for f_, p in card_pages(cs[cid])[:3]) if cid in cs else ""
        items = "\n\n".join(f"[idx] {i}\n[질문] {x['question']}\n[답] {x['answer']}" for i, x in enumerate(rec["items"]))
        jobs.append((dest, VERIFY_PROMPT.replace("{evidence}", ev).replace("{items}", items)))
    for f in sorted((OUT / "pairs").glob("chunk_*.json")):
        dest = out / f"pairs__{f.stem}.json"
        if dest.exists():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        cids = sorted({x["source"]["concept_id"] for x in rec["items"] if x["source"].get("concept_id") in cs})
        ev = "\n".join(f"[{x}] {cs[x].get('core_answer_ko', '')} {cs[x].get('misconceptions_ko', '')}" for x in cids)
        items = "\n\n".join(f"[idx] {i}\n[질문] {x['question']}\n[답] {x['answer']}" for i, x in enumerate(rec["items"]))
        jobs.append((dest, VERIFY_PROMPT.replace("{evidence}", ev).replace("{items}", items)))
    for f in sorted((OUT / "truths").glob("chunk_*.json")):
        dest = out / f"truths__{f.stem}.json"
        if dest.exists():
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        ev = "\n".join(f"[{x}] {card_text(cs[x])}" for x in rec["concepts"] if x in cs)
        items = "\n\n".join(f"[idx] {i}\n[질문] {x['question']}\n[답] {x['answer']}" for i, x in enumerate(rec["items"]))
        jobs.append((dest, VERIFY_PROMPT.replace("{evidence}", ev).replace("{items}", items)))

    def run(job):
        dest, prompt = job
        raw = call_codex(prompt, model, reasoning)
        try:
            res = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            print("unparsed:", dest.name, raw.get("stderr_tail", "")[-300:])
            return
        dest.write_text(json.dumps({"checker": {"tool": "codex", "model": model, "reasoning": reasoning},
                                    "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok", dest.name, sum(x.get("verdict") == "ok" for x in res), "/", len(res))

    print(len(jobs), "verify calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, jobs))


# ---------------------------------------------------------------- paraphrase control (arm C)

PARA_PROMPT = """아래 각 항목은 NLP 학습용 질문·답입니다. 각 항목을 **같은 내용, 같은 질문 유형**으로 다르게 표현한 질문·답 하나씩을 쓰세요.

규칙:
- 질문은 묻는 내용과 유형(정의, 이유, 예/아니오 등)을 바꾸지 않고 표현만 바꿉니다. 물음표로 끝납니다.
- 답은 원래 답과 같은 사실만 담고 표현을 바꿉니다. 새로운 사실을 더하거나 빼지 않습니다. 원래 답이 "아니다."나 "그렇다."로 시작하면 그대로 시작합니다.
- 한국어 평서형 "~다.", 원래 답과 비슷한 길이. 전문 용어는 원래 답처럼 영어 원어로 씁니다.

출력은 마크다운 없이 순수 JSON 배열만:
[{"id": "원래 id", "question": "...", "answer": "..."}]

항목:
"""
PARA = OUT / "paraphrase_control"


def paraphrase(model: str, workers: int, n: int = 4000, batch: int = 25, first: int = 4000) -> None:
    """Arm C: same row count as v1.7, but only re-expressions of existing rows (no new types,
    no new facts). Separates the effect of thinking-type diversity from more rows/steps."""
    import random

    from ktide.judge import extract_json_array

    out = PARA / "raw"
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in train_rows() if r.get("question_type") != "calculation"]
    random.Random(11).shuffle(rows)
    by: dict = {}
    for r in rows:
        by.setdefault(r.get("concept_id"), []).append(r)
    order = []
    while any(by.values()):
        for k in list(by):
            if by[k]:
                order.append(by[k].pop())
    # the first `first` rows are the original 2026-12-11 selection (chunks 0..159 already exist);
    # rows beyond it are only taken when the source itself is below the eval cosine guard, since
    # paraphrases of eval-near sources are removed by build-control anyway (57% of the first batch).
    pick = order[:first]
    if n > first:
        rest = order[first:]
        cos = (embed([r["question_ko"] for r in rest]) @ embed(eval_questions()).T).max(dim=1).values.tolist()
        pick += [r for r, c in zip(rest, cos, strict=True) if c < EVAL_COSINE][:n - first]
    chunks = [pick[i:i + batch] for i in range(0, len(pick), batch)]

    def run(args):
        k, chunk = args
        dest = out / f"chunk_{k:03d}.json"
        if dest.exists():
            return
        body = "\n\n".join(f"[id] {r['qa_id']}\n[질문] {r['question_ko']}\n[답] {r['answer_preserved_ko']}" for r in chunk)
        raw = call_claude_batch(PARA_PROMPT + body, model, "medium")
        try:
            items = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            print("unparsed chunk", k)
            return
        src = {r["qa_id"]: r for r in chunk}
        keep = [x | {"source": {k2: src[x["id"]].get(k2) for k2 in ("qa_id", "concept_id", "concepts", "question_type")}}
                for x in items if x.get("id") in src]
        dest.write_text(json.dumps({"teacher": {"tool": "claude-code", "model": model, "effort": "medium"},
                                    "items": keep}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok chunk", k, len(keep))

    print(len(pick), "rows,", len(chunks), "calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, enumerate(chunks)))


def paraphrase2(model: str, workers: int, n: int = 250, batch: int = 25, max_cos: float = 0.88) -> None:
    """Arm C top-up: a second, differently worded paraphrase of existing rows whose own question is
    well below the eval guard (source cosine < max_cos), when the first-pass pool falls short of B."""
    import random

    from ktide.judge import extract_json_array

    out = PARA / "raw"
    first = {}
    for f in sorted(out.glob("chunk_[0-9]*.json")):
        for x in json.loads(f.read_text(encoding="utf-8"))["items"]:
            first[x["source"]["qa_id"]] = x
    rows = [r for r in train_rows() if r["qa_id"] in first]
    random.Random(12).shuffle(rows)
    cos = (embed([r["question_ko"] for r in rows]) @ embed(eval_questions()).T).max(dim=1).values.tolist()
    pick = [r for r, c in zip(rows, cos, strict=True) if c < max_cos][:n]
    chunks = [pick[i:i + batch] for i in range(0, len(pick), batch)]
    prompt = PARA_PROMPT.replace("항목:\n", "이미 쓴 바꿔 표현([이전])과도 다른 표현으로 쓰세요.\n\n항목:\n")

    def run(args):
        k, chunk = args
        dest = out / f"chunk_v2_{k:03d}.json"
        if dest.exists():
            return
        body = "\n\n".join(f"[id] {r['qa_id']}\n[질문] {r['question_ko']}\n[답] {r['answer_preserved_ko']}\n"
                            f"[이전] {first[r['qa_id']]['question']}" for r in chunk)
        raw = call_claude_batch(prompt + body, model, "medium")
        try:
            items = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            print("unparsed chunk v2", k)
            return
        src = {r["qa_id"]: r for r in chunk}
        keep = [x | {"variant": 2, "source": {k2: src[x["id"]].get(k2) for k2 in ("qa_id", "concept_id", "concepts", "question_type")}}
                for x in items if x.get("id") in src]
        dest.write_text(json.dumps({"teacher": {"tool": "claude-code", "model": model, "effort": "medium"},
                                    "items": keep}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ok chunk v2", k, len(keep))

    print(len(pick), "rows,", len(chunks), "calls")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(run, enumerate(chunks)))


# ---------------------------------------------------------------- build

MAX_EOJEOL = 35
SOURCE_TALK = re.compile(r"(강의|슬라이드|그림|교재|위 내용|위의 내용|본문에서)")
EVAL_DICE = 0.6      # any evaluation question (Dev/test/Gold/Basic/Challenge)
# multilingual-e5-small, any evaluation question. Calibrated 2026-12-11: unrelated NLP question pairs
# score ~0.79 (median), known paraphrase pairs 0.896 at the 5th percentile; 0.85 removed 3,867 of
# 3,676+ candidates (almost everything on the same topic), so 0.90 = "as close as 95% of paraphrases".
EVAL_COSINE = 0.90
# Short yes/no questions score high on form alone: of 394 true claims, 263 were >= 0.90 although a
# hand-read of 0.90-0.93 pairs showed different claims on the same topic, while 0.93-0.95 mixed in
# the same claim reworded. Judgment rows in [EVAL_COSINE, JUDGE_COSINE) are kept only when the
# leakcheck stage (Claude, pair by pair against the nearest evaluation question) says "different".
JUDGE_COSINE = 0.93
LEAK_DIR = OUT / "leakcheck"
NUMS = re.compile(r"\d+(?:\.\d+)?")
TRAIN_DICE = 0.8     # existing training questions (judgment rows exempt: pairs are near-copies by design)
NEW_DICE = 0.8       # within the new rows (judgment rows exempt)
DIAG_SETS = [Path("My-TEST/answer_key.json"), Path("My-TEST/challenge100/answer_key.json")]


def eval_questions() -> list[str]:
    from ktide.evalset.score import load_eval

    qs = [it["question_ko"] for it in load_eval().values()]
    for p in DIAG_SETS:
        if p.exists():
            qs += [x["question"] for x in json.loads(p.read_text(encoding="utf-8"))]
    return qs


def embed(texts: list[str], batch: int = 64):
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = "intfloat/multilingual-e5-small"
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok([f"query: {t}" for t in texts[i:i + batch]], padding=True, truncation=True,
                      max_length=128, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=-1))
    return torch.cat(out)


def rule_problems(q: str, a: str, cids: list[str], names: dict, kind: str) -> list[str]:
    from ktide.train_data.align_qa import form_problems, korean_names, term_problems

    out = []
    if not q.strip().endswith("?"):
        out.append("question must end with ?")
    n = len(a.split())
    if not 1 <= n <= MAX_EOJEOL:
        out.append(f"answer eojeol {n}")
    if not a.strip().endswith("다.") or re.search(r"((?<!아)니다|요)\.?$", a.strip()):
        out.append("answer must end in plain ~다.")
    if SOURCE_TALK.search(q + " " + a):
        out.append("mentions the source material")
    if kind != "calc":
        out += form_problems(q, a)
    out += term_problems(a, korean_names(cids, names))
    return out


def isolate(kept: list[dict], stats, check_train: bool, tag: str = "B") -> list[dict]:
    """Drop rows whose question is close to any evaluation question (character dice or e5
    cosine), exact duplicates, and (check_train) near-copies of existing or other new rows."""
    from ktide.evalset.split_check import norm
    from ktide.train_data.augment_qa import dice, tri

    evq = eval_questions()
    ev_tri = [tri(q) for q in evq]
    best = (embed([r["question_ko"] for r in kept]) @ embed(evq).T).max(dim=1)
    cos, near = best.values.tolist(), best.indices.tolist()
    old = train_rows()
    tr_tri = [tri(r["question_ko"]) for r in old] if check_train else []
    seen = {norm(r["question_ko"]) for r in old}
    leak_ok = {}
    if (LEAK_DIR / "verdicts.json").exists():
        leak_ok = json.loads((LEAK_DIR / "verdicts.json").read_text(encoding="utf-8"))
    pending = []
    out, new_tri = [], []
    for r, c, j in zip(kept, cos, near, strict=True):
        q = r["question_ko"]
        g = tri(q)
        if norm(q) in seen:
            stats["dup_exact"] += 1
            continue
        if max(dice(g, x) for x in ev_tri) >= EVAL_DICE:
            stats["eval_dice"] += 1
            continue
        if r.get("_kind") == "calc":
            # same formula with other numbers is practice, not a leak: e5 scores those >= 0.9 (147/176);
            # a leak is the same numbers as the closest evaluation question
            if NUMS.findall(q) and sorted(NUMS.findall(q)) == sorted(NUMS.findall(evq[j])):
                stats["eval_calc_same_numbers"] += 1
                continue
        elif r.get("_kind") == "judge" and EVAL_COSINE <= c < JUDGE_COSINE:
            verdict = leak_ok.get(q)
            if verdict != "different":
                stats["judge_band_" + (verdict or "unchecked")] += 1
                if verdict is None:
                    pending.append({"question": q, "eval_question": evq[j], "cosine": round(c, 3)})
                continue
            stats["judge_band_kept"] += 1
        elif c >= EVAL_COSINE:
            stats["eval_cosine"] += 1
            continue
        # judgment pairs are near-copies by design; calc rows share a template and differ in numbers
        if check_train and r.get("_kind") not in ("judge", "calc"):
            if max(dice(g, x) for x in tr_tri) >= TRAIN_DICE:
                stats["train_dice"] += 1
                continue
            if new_tri and max(dice(g, x) for x in new_tri) >= NEW_DICE:
                stats["new_dice"] += 1
                continue
            new_tri.append(g)
        seen.add(norm(q))
        r["eval_max_cosine"] = round(c, 3)
        out.append(r)
    if pending:
        LEAK_DIR.mkdir(parents=True, exist_ok=True)
        (LEAK_DIR / f"pending_{tag}.json").write_text(json.dumps(pending, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


LEAK_PROMPT = """아래 각 쌍에서 [학습] 질문은 학습 데이터 후보이고 [평가] 질문은 평가용 질문이다.
[학습] 질문과 그 정답을 학습하면 [평가] 질문의 정답(또는 그 핵심 주장)을 그대로 알게 되는지 판정하라.
같은 사실·주장을 묻거나, 표현만 바꾸었거나, 예/아니오를 뒤집은 것이면 "same"이다.
같은 주제라도 다른 사실·성질·조건을 묻는다면 "different"이다. 애매하면 "same"으로 한다.
JSON 배열만 출력하라: [{"i": 번호, "verdict": "same" 또는 "different"}]

"""


def leakcheck(model: str, workers: int, batch: int = 20) -> None:
    """Judge pending borderline judgment rows (written by build) against their nearest evaluation
    question; results accumulate in leakcheck/verdicts.json keyed by the training question."""
    from ktide.judge import extract_json_array

    pend = [p for f in sorted(LEAK_DIR.glob("pending*.json")) for p in json.loads(f.read_text(encoding="utf-8"))]
    vpath = LEAK_DIR / "verdicts.json"
    done = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}
    pend = [p for p in pend if p["question"] not in done]
    chunks = [pend[i:i + batch] for i in range(0, len(pend), batch)]

    def run(chunk):
        body = "\n".join(f"{i}. [학습] {p['question']}\n   [평가] {p['eval_question']}" for i, p in enumerate(chunk))
        raw = call_claude_batch(LEAK_PROMPT + body, model, "high")
        try:
            got = {x["i"]: x["verdict"] for x in extract_json_array(raw["text"])}
        except (ValueError, json.JSONDecodeError, KeyError, TypeError):
            print("unparsed leak batch")
            return {}
        return {p["question"]: got[i] for i, p in enumerate(chunk) if got.get(i) in ("same", "different")}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(run, chunks):
            done.update(res)
    vpath.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    import collections
    print(len(pend), "pending;", collections.Counter(done.values()))


def build(seed: int = 0) -> dict:
    import collections
    import hashlib
    import random

    from ktide.train_data.reasoning_calc import rows as calc_rows

    dest = OUT / "qa.jsonl"
    if dest.exists():
        raise SystemExit(f"{dest} exists; never overwritten")
    nc = new_cards()
    names = concept_names() | {k: v["_names"] for k, v in nc.items()}
    stats: collections.Counter = collections.Counter()
    cand = []

    def verdicts(path: Path) -> dict | None:
        if not path.exists():
            return None
        return {int(x["idx"]): x for x in json.loads(path.read_text(encoding="utf-8"))["results"] if "idx" in x}

    for f in sorted((OUT / "gen").glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        v = verdicts(OUT / "verify" / f"gen__{f.stem}.json")
        if v is None:
            stats["gen_unverified_files"] += 1
            continue
        for i, x in enumerate(rec["items"]):
            r = v.get(i)
            if not r or r.get("verdict") not in ("ok", "fix"):
                stats[f"gen_{(r or {}).get('verdict', 'missing')}"] += 1
                continue
            a = (r.get("fixed_answer") or x["answer"]) if r["verdict"] == "fix" else x["answer"]
            t = x.get("type", "")
            judge = t == "judge_pair"
            cand.append({
                "qa_id": f"r7-{rec['concept_id']}-{t}-{i}", "question_ko": x["question"].strip(),
                "answer_preserved_ko": a.strip(), "concepts": [c for c in x.get("concepts", []) if c in names] or [rec["concept_id"]],
                "concept_id": rec["concept_id"], "question_type": "judgment" if judge else t,
                **({"verdict": "yes" if x.get("pair") == "true" else "no", "pair_role": x.get("pair")} if judge else {}),
                "aug": "reasoning_v1_7", "basis": "coverage_v1_7" if rec["concept_id"] in nc else "cku_v3_1+lecture",
                "generator": rec["teacher"], "verify": {"tool": "codex", "verdict": r["verdict"]}, "_kind": "judge" if judge else "reason",
            })
    partners = []
    for f in sorted((OUT / "pairs").glob("chunk_*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        v = verdicts(OUT / "verify" / f"pairs__{f.stem}.json")
        if v is None:
            stats["pair_unverified_files"] += 1
            continue
        for i, x in enumerate(rec["items"]):
            r = v.get(i)
            if not r or r.get("verdict") not in ("ok", "fix"):
                stats[f"pair_{(r or {}).get('verdict', 'missing')}"] += 1
                continue
            a = (r.get("fixed_answer") or x["answer"]) if r["verdict"] == "fix" else x["answer"]
            cid = x["source"].get("concept_id")
            partners.append({
                "qa_id": f"r7p-{x['id']}", "question_ko": x["question"].strip(), "answer_preserved_ko": a.strip(),
                "concepts": [cid] if cid in names else [], "concept_id": cid, "question_type": "judgment",
                "verdict": "yes", "pair_role": "true_partner", "source_qa_id": x["id"],
                "aug": "pair_partner_v1_7", "basis": "existing_false_claim", "generator": rec["teacher"],
                "verify": {"tool": "codex", "verdict": r["verdict"]}, "_kind": "judge",
            })
    for f in sorted((OUT / "truths").glob("chunk_*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        v = verdicts(OUT / "verify" / f"truths__{f.stem}.json")
        if v is None:
            stats["truth_unverified_files"] += 1
            continue
        for i, x in enumerate(rec["items"]):
            r = v.get(i)
            if not r or r.get("verdict") not in ("ok", "fix"):
                stats[f"truth_{(r or {}).get('verdict', 'missing')}"] += 1
                continue
            a = (r.get("fixed_answer") or x["answer"]) if r["verdict"] == "fix" else x["answer"]
            cid = x["concept_id"]
            partners.append({
                "qa_id": f"r7t-{f.stem[-3:]}-{i}", "question_ko": x["question"].strip(), "answer_preserved_ko": a.strip(),
                "concepts": [cid] if cid in names else [], "concept_id": cid, "question_type": "judgment",
                "verdict": "yes", "pair_role": "true_claim", "aug": "true_claim_v1_7", "basis": "concept_card",
                "generator": rec["teacher"], "verify": {"tool": "codex", "verdict": r["verdict"]}, "_kind": "judge",
            })
    # calculation about 5% of the new rows (user plan); 10 per generator gives 150 before filters (~80% survive eval dice)
    for g, cid, q, a in calc_rows(10, 17):
        cand.append({"qa_id": f"r7c-{g[2:]}-{len([c for c in cand if c['_kind'] == 'calc'])}", "question_ko": q,
                     "answer_preserved_ko": a, "concepts": [cid], "concept_id": cid, "question_type": "calculation",
                     "aug": "calculation_v1_7", "basis": "generated_arithmetic",
                     "generator": {"tool": "reasoning_calc", "function": g, "seed": 17}, "_kind": "calc"})
    stats["candidates"], stats["partner_candidates"] = len(cand), len(partners)

    # rule checks
    kept = []
    for r in cand + partners:
        p = rule_problems(r["question_ko"], r["answer_preserved_ko"], r["concepts"], names, r["_kind"])
        if r.get("pair_role") in ("true", "true_partner", "true_claim") and not YES.match(r["answer_preserved_ko"]):
            p.append("true pair must start with 그렇다")
        if r.get("pair_role") == "false" and not NO.match(r["answer_preserved_ko"]):
            p.append("false pair must start with 아니다")
        if p:
            stats["rule:" + p[0].split(":")[0][:40]] += 1
            continue
        kept.append(r)

    out = isolate(kept, stats, check_train=True)

    # yes/no balance over all training data: existing + new, then true partners fill the gap
    old = train_rows()
    yes = sum(bool(YES.match(r.get("answer_preserved_ko", ""))) for r in old)
    no = sum(bool(NO.match(r.get("answer_preserved_ko", ""))) for r in old)
    main_rows = [r for r in out if r.get("pair_role") not in ("true_partner", "true_claim")]
    yes += sum(bool(YES.match(r["answer_preserved_ko"])) for r in main_rows)
    no += sum(bool(NO.match(r["answer_preserved_ko"])) for r in main_rows)
    pool = [r for r in out if r.get("pair_role") in ("true_partner", "true_claim")]
    random.Random(seed).shuffle(pool)
    take = pool[:max(0, no - yes)]
    final = main_rows + take
    stats["partners_available"], stats["partners_used"] = len(pool), len(take)
    with dest.open("w", encoding="utf-8") as fh:
        for r in final:
            r.pop("_kind", None)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    yes_all, no_all = yes + len(take), no
    summary = {
        "rows": len(final),
        "by_type": dict(collections.Counter(r["question_type"] for r in final)),
        "concepts_per_row": dict(collections.Counter(min(len(r["concepts"]), 3) for r in final)),
        "yes_no_all_training": {"yes": yes_all, "no": no_all},
        "answer_eojeol_mean": round(sum(len(r["answer_preserved_ko"].split()) for r in final) / len(final), 1),
        "filters": dict(stats), "thresholds": {"eval_dice": EVAL_DICE, "eval_cosine": EVAL_COSINE, "judge_cosine": JUDGE_COSINE,
                                               "train_dice": TRAIN_DICE, "new_dice": NEW_DICE, "max_eojeol": MAX_EOJEOL},
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def build_control(seed: int = 0) -> dict:
    """Arm C data: paraphrases of existing rows, same rule checks and eval isolation as B
    (near-copies of the source row are expected and allowed), trimmed to B's row count."""
    import collections
    import hashlib
    import random

    dest = PARA / "qa.jsonl"
    if dest.exists():
        raise SystemExit(f"{dest} exists; never overwritten")
    n_b = sum(1 for line in (OUT / "qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    names = concept_names()
    stats: collections.Counter = collections.Counter()
    cand = []
    for f in sorted((PARA / "raw").glob("chunk_*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        for x in rec["items"]:
            s = x["source"]
            cand.append({"qa_id": f"pc{x.get('variant', '')}-{s['qa_id']}", "question_ko": x["question"].strip(),
                         "answer_preserved_ko": x["answer"].strip(),
                         "concepts": [c for c in (s.get("concepts") or [s.get("concept_id")]) if c in names],
                         "concept_id": s.get("concept_id"), "question_type": s.get("question_type"),
                         "source_qa_id": s["qa_id"], "aug": "paraphrase_control_v1_7", "basis": "existing_row",
                         "generator": rec["teacher"],
                         # same borderline treatment as B's judgment rows (leakcheck band)
                         "_kind": "judge" if s.get("question_type") == "judgment" else "para"})
    kept = []
    for r in cand:
        p = rule_problems(r["question_ko"], r["answer_preserved_ko"], r["concepts"], names, "para")
        if p:
            stats["rule:" + p[0].split(":")[0][:40]] += 1
            continue
        kept.append(r)
    out = isolate(kept, stats, check_train=False, tag="C")
    random.Random(seed).shuffle(out)
    final = out[:n_b]
    stats["available"], stats["target_rows_B"] = len(out), n_b
    with dest.open("w", encoding="utf-8") as fh:
        for r in final:
            r.pop("_kind", None)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"rows": len(final), "by_type": dict(collections.Counter(r["question_type"] for r in final)),
               "answer_eojeol_mean": round(sum(len(r["answer_preserved_ko"].split()) for r in final) / max(1, len(final)), 1),
               "filters": dict(stats), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    (PARA / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["coverage", "generate", "pairs", "verify", "build", "paraphrase", "build-control", "truths", "leakcheck", "paraphrase2", "show-prompt"])
    ap.add_argument("--model", default=None, help="default: claude-opus-5-5 (teacher), gpt-6.2-sol (verify)")
    ap.add_argument("--reasoning", default="medium")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="concept ids (pilot)")
    ap.add_argument("--n", type=int, default=4000, help="paraphrase: source rows")
    args = ap.parse_args(argv)
    model = args.model or ("gpt-6.2-sol" if args.stage == "verify" else "claude-opus-5-5")
    if args.stage == "coverage":
        coverage(model, args.workers)
    elif args.stage == "generate":
        generate(model, args.workers, args.only, new_cards())
    elif args.stage == "pairs":
        pairs(model, args.workers)
    elif args.stage == "verify":
        verify(model, args.workers, args.reasoning)
    elif args.stage == "paraphrase":
        paraphrase(model, args.workers, n=args.n)
    elif args.stage == "paraphrase2":
        paraphrase2(model, args.workers)
    elif args.stage == "leakcheck":
        leakcheck(model, args.workers)
    elif args.stage == "truths":
        truths(model, args.workers)
    elif args.stage == "build-control":
        print(json.dumps(build_control(), ensure_ascii=False, indent=1))
    elif args.stage == "build":
        print(json.dumps(build(), ensure_ascii=False, indent=1))
    elif args.stage == "show-prompt":
        nc = new_cards()
        cs, names = cards() | nc, concept_names() | {k: v["_names"] for k, v in nc.items()}
        print(gen_prompt(args.only[0], cs, names, page_index_of(cs), load_aspects()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
