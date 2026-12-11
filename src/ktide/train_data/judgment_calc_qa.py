# ruff: noqa: E501  (answer templates are kept on one line so they read as sentences)
"""Judgment and calculation QA (assignment v1.6): the two question types the intent matrix
(v1.5) does not cover.

Why (AUG_e6 on Dev): judgment 1/11 correct, calculation 1/6. Judgment answers mostly skipped
the verdict and drifted into a definition; v1.4 has 334 answers starting "아니다." and only 5
starting "그렇다.", so the verdict habit is weak and one-sided. Calculation answers named the
formula but did not do the arithmetic.

Judgment: per concept one false claim ("아니다. ...") and one true claim ("그렇다. ..."),
written by a manual writer from the CKU card (definition, limitation, misconception fields)
and stored in <out>/judgment_manual.json as [cid, "no"|"yes", q1, q2, answer]. Each claim is
asked with both questions plus a Korean-term variant of the first one.

Calculation: template generators with random numbers; every number in an answer is computed
here, so the arithmetic is correct by construction. Answers put the result first
("0.67이다. ...") and stay within 40 eojeol.

Guards as in matrix_qa: questions with dice >= 0.6 to Gold or >= 0.8 to any other eval item
are dropped; answers pass the shared answer, form and term checks.

Usage:
    uv run python -m ktide.train_data.judgment_calc_qa [--per-gen 6] [--seed 0]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random

from ktide.evalset.score import load_eval
from ktide.evalset.split_check import norm
from ktide.train_data.align_qa import form_problems, korean_names, term_problems
from ktide.train_data.assignment_qa import GOLD, PRIVATE
from ktide.train_data.augment_qa import Checker
from ktide.train_data.matrix_qa import CONCEPTS, has_final

OUT = PRIVATE / "train" / "assignment_v1_6_jc"
PARTICLE_PAIRS = [("은", "는"), ("이", "가"), ("을", "를"), ("과", "와"), ("으로", "로")]


def _final(s: str) -> tuple[bool, bool]:
    """(ends in a consonant, that consonant is ㄹ) for the last readable character of s."""
    ch = next((c for c in reversed(s) if c.isalnum()), "")
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        return jong != 0, jong == 8
    if ch.isdigit():
        return ch in "0136789", ch in "178"  # 영 일 삼 육 칠 팔 구; 일 칠 팔 end in ㄹ
    f = has_final(ch.upper() if len(s) <= 6 and s.isupper() else s)
    return f, f and ch.upper() in "LR"


def da(s: str) -> str:
    """copula: '0.75' -> '0.75다', '0.6' -> '0.6이다'."""
    return s + ("이다" if _final(s)[0] else "다")


def obj(s: str) -> str:
    return s + ("을" if _final(s)[0] else "를")


def wa(s: str) -> str:
    return s + ("과" if _final(s)[0] else "와")


def ro(s: str) -> str:
    f, rieul = _final(s)
    return s + ("으로" if f and not rieul else "로")


def fix_particle(text: str, term: str) -> str:
    """Make the particle right after `term` agree with its final consonant."""
    final = has_final(term)
    for wf, wo in PARTICLE_PAIRS:
        for p in (wf, wo):
            if text.startswith(term + p) or (term + p + " ") in text:
                return text.replace(term + p, term + (wf if final else wo), 1)
    return text


def korean_variant(q: str, m: dict) -> str | None:
    en, ko = m["canonical_term"], (m.get("ko_name") or "").strip()
    if not ko or ko == en or ko.isascii() or en not in q:
        return None
    return fix_particle(q.replace(en, ko, 1), ko)


# ---------- calculation generators: each returns (concept_id, question, answer) ----------


def r2(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def tidy(x: float, nd: int = 3) -> str:
    s = f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return s or "0"


ASK = ["얼마인가?", "계산하면 얼마인가?", "무엇인가?"]
ROUND = [" 소수 둘째 자리까지 반올림하라.", " 소수 둘째 자리까지 구하라.", "(소수 둘째 자리까지)"]


def g_precision(r):
    tp, fp, fn = r.randint(5, 60), r.randint(1, 30), r.randint(1, 30)
    p = tp / (tp + fp)
    q = f"TP {tp}, FP {fp}, FN {fn}일 때 Precision은?{r.choice(ROUND)}"
    return "precision", q, f"{da(r2(p))}. Precision은 TP/(TP+FP) = {tp}/{tp + fp}로, FN은 쓰지 않는다."


def g_recall(r):
    tp, fp, fn = r.randint(5, 60), r.randint(1, 30), r.randint(1, 30)
    v = tp / (tp + fn)
    term = r.choice(["Recall", "재현율(Recall)"])
    q = f"TP가 {tp}, FP가 {fp}, FN이 {fn}이면 {term}은?{r.choice(ROUND)}"
    return "recall", q, f"{da(r2(v))}. Recall은 TP/(TP+FN) = {tp}/{tp + fn}로, FP는 쓰지 않는다."


def g_f1(r):
    p, rc = r.choice([0.5, 0.6, 0.8, 0.9, 0.4, 0.75]), r.choice([0.5, 0.6, 0.3, 0.9, 0.2, 0.4])
    f = 2 * p * rc / (p + rc)
    q = f"Precision이 {p}, Recall이 {rc}일 때 F1 Score는?{r.choice(ROUND)}"
    return "f1", q, (f"{da(r2(f))}. F1은 조화평균 2PR/(P+R) = 2×{p}×{rc}/({p}+{rc}) = "
                     f"{da(tidy(2 * p * rc, 4) + '/' + tidy(p + rc))}.")


def g_accuracy(r):
    tp, tn, fp, fn = (r.randint(5, 50) for _ in range(4))
    n = tp + tn + fp + fn
    q = f"TP {tp}, TN {tn}, FP {fp}, FN {fn}인 분류기의 Accuracy는?{r.choice(ROUND)}"
    return "accuracy", q, f"{da(r2((tp + tn) / n))}. Accuracy는 (TP+TN)/전체 = {da(f'{tp + tn}/{n}')}."


def g_softmax(r):
    k = r.choice([2, 3])
    z = sorted(r.sample([0, 1, 2, 3], k), reverse=True)
    e = [math.exp(x) for x in z]
    p = e[0] / sum(e)
    zs = ", ".join(map(str, z))
    es = "+".join(r2(x) for x in e)
    q = f"Logit이 ({zs})일 때 Softmax를 적용한 첫 번째 클래스의 확률은?{r.choice(ROUND)}"
    return "softmax", q, f"약 {da(r2(p))}. e^{z[0]}/({'+'.join('e^' + str(x) for x in z)}) ≈ {ro(r2(e[0]) + '/(' + es + ')')} 계산한다."


def g_scaled_attention(r):
    dk = r.choice([4, 16, 64])
    s = math.sqrt(dk)
    a, b = r.choice([1, 2, 3]), r.choice([0, 1])
    if a == b:
        a += 1
    d1, d2 = int(a * s), int(b * s)
    w = math.exp(a) / (math.exp(a) + math.exp(b))
    q = (f"d_k={dk}에서 Query와 두 Key의 Dot Product가 [{d1}, {d2}]이면 Scaled Dot-Product Attention이 "
         f"첫 번째 Key에 주는 가중치는?{r.choice(ROUND)}")
    return "scaled_attention", q, (f"약 {da(r2(w))}. 점수를 √{dk}={ro(str(int(s)))} 나눈 [{a}, {b}]에 Softmax를 적용해 "
                                   f"{ro(f'e^{a}/(e^{a}+e^{b})')} 구한다.")


def g_sigmoid(r):
    x = r.choice([0, 1, 2, -1, -2, 3])
    v = 1 / (1 + math.exp(-x))
    q = f"입력이 {x}일 때 Sigmoid의 출력은?{r.choice(ROUND)}"
    return "sigmoid", q, f"약 {da(r2(v))}. Sigmoid(x)=1/(1+e^(−x))이므로 {ro(f'1/(1+e^{-x})')} 계산한다."


WORDS = [("I", ["like", "want"], ["tea", "milk", "coffee"]), ("you", ["like", "want"], ["tea", "milk", "juice"])]


def g_bigram(r):
    subj, verbs, objs = r.choice(WORDS)
    v = r.choice(verbs)
    sents = [(r.choice(["I", "you", "we"]), v, r.choice(objs)) for _ in range(r.choice([3, 4]))]
    target = sents[0][2]
    cv = sum(1 for s in sents if s[1] == v)
    cvw = sum(1 for s in sents if s[1] == v and s[2] == target)
    corpus = ", ".join(f"'<s> {' '.join(s)} </s>'" for s in sents)
    p = cvw / cv
    q = f"말뭉치 {corpus}에서 MLE로 추정한 Bigram 확률 P({target}|{v})는?"
    return "bigram", q, f"{da(tidy(p, 2) if p in (0.5, 1, 0.25, 0.75) else '약 ' + r2(p))}. C({v}, {target})={obj(str(cvw))} C({v})={ro(str(cv))} 나눈 값이다."


def g_laplace(r):
    c_vw, c_v, vocab = r.randint(0, 5), r.randint(6, 20), r.choice([10, 20, 50, 100])
    p = (c_vw + 1) / (c_v + vocab)
    q = (f"C(w_prev, w)={c_vw}, C(w_prev)={c_v}, 어휘 크기 V={vocab}일 때 Laplace Smoothing을 적용한 "
         f"Bigram 확률 P(w|w_prev)는?{r.choice(ROUND).replace('둘째', '셋째')}")
    return "laplace_smoothing", q, (f"약 {da(r2(p, 3))}. (C(w_prev, w)+1)/(C(w_prev)+V) = "
                                    f"{ro(f'{c_vw + 1}/{c_v + vocab}')} 계산한다.")


def g_add_k(r):
    c_vw, c_v, vocab, k = r.randint(0, 4), r.randint(5, 20), r.choice([10, 20, 50]), r.choice([0.5, 0.1])
    p = (c_vw + k) / (c_v + k * vocab)
    q = f"C(w_prev, w)={c_vw}, C(w_prev)={c_v}, V={vocab}, k={k}일 때 Add-k Smoothing 확률은?{r.choice(ROUND).replace('둘째', '셋째')}"
    return "add_k_smoothing", q, (f"약 {da(r2(p, 3))}. (C+k)/(C(w_prev)+kV) = {tidy(c_vw + k)}/"
                                  f"{ro(tidy(c_v + k * vocab))} 계산한다.")


def g_perplexity(r):
    base = r.choice([2, 4, 5, 10])
    n = r.choice([2, 3, 4])
    probs = [1 / base] * n
    q = f"길이 {n}인 문장의 각 토큰 확률이 모두 {tidy(1 / base)}일 때 Perplexity는?"
    return "perplexity", q, (f"{da(str(base))}. Perplexity는 P(W)^(−1/N) = ({tidy(1 / base)}^{n})^(−1/{n}) = "
                             f"{da('1/' + tidy(probs[0]))}.")


def g_perplexity2(r):
    p = r.choice([[0.5, 0.25, 0.125], [0.5, 0.5, 0.25, 0.25], [0.25, 0.5, 0.125], [0.1, 0.1, 1.0]])
    prod = math.prod(p)
    pp = prod ** (-1 / len(p))
    ps = ", ".join(tidy(x) for x in p)
    q = f"토큰 확률이 {ps}인 시퀀스의 Perplexity는?{r.choice(ROUND)}"
    return "perplexity", q, (f"약 {da(r2(pp))}. 확률의 곱 {tidy(prod, 6)}에 −1/{len(p)} 제곱을 취한다.")


def g_cross_entropy(r):
    p = r.choice([0.5, 0.25, 0.8, 0.1, 0.9, 0.2])
    v = -math.log(p)
    q = f"정답 클래스에 모델이 준 확률이 {p}일 때 Cross-entropy 손실은? 자연로그 기준, 소수 둘째 자리까지 구하라."
    return "cross_entropy", q, f"약 {da(r2(v))}. 단일 정답 분류의 Cross-entropy는 −ln p(정답) = −ln {da(str(p))}."


def g_nll(r):
    p = [r.choice([0.5, 0.25, 0.1, 0.8]) for _ in range(r.choice([2, 3]))]
    v = -sum(math.log(x) for x in p)
    q = f"토큰별 정답 확률이 {', '.join(map(str, p))}일 때 NLL 합은? 자연로그 기준, 소수 둘째 자리까지 구하라."
    return "negative_log_likelihood", q, (f"약 {da(r2(v))}. 각 정답 확률의 −ln 값을 더한다: "
                                          f"{' + '.join(r2(-math.log(x)) for x in p)}.")


def g_naive_bayes(r):
    pa = r.choice([0.3, 0.4, 0.5, 0.6])
    pb = round(1 - pa, 1)
    la = [r.choice([0.1, 0.2, 0.3]) for _ in range(2)]
    lb = [r.choice([0.05, 0.1, 0.2]) for _ in range(2)]
    sa, sb = pa * la[0] * la[1], pb * lb[0] * lb[1]
    if abs(sa - sb) < 1e-9:
        la[0] += 0.1
        sa = pa * la[0] * la[1]
    win = "긍정" if sa > sb else "부정"
    q = (f"P(긍정)={pa}, P(부정)={pb}, P(좋다|긍정)={tidy(la[0])}, P(배우|긍정)={tidy(la[1])}, "
         f"P(좋다|부정)={tidy(lb[0])}, P(배우|부정)={tidy(lb[1])}일 때 문서 '좋다 배우'를 Naive Bayes로 분류하면?")
    return "naive_bayes", q, (f"{win}으로 분류한다. Prior와 단어 Likelihood를 곱한 점수가 긍정 {tidy(sa, 4)}, "
                              f"부정 {da(tidy(sb, 4))}.")


def g_bayes(r):
    prior = r.choice([0.01, 0.1, 0.2, 0.5])
    sens, fpr = r.choice([0.9, 0.8, 0.95]), r.choice([0.1, 0.05, 0.2])
    num = sens * prior
    den = num + fpr * (1 - prior)
    q = f"P(A)={prior}, P(B|A)={sens}, P(B|not A)={fpr}일 때 Bayes Rule로 구한 P(A|B)는?{r.choice(ROUND)}"
    return "bayes_rule", q, (f"약 {da(r2(num / den))}. P(B|A)P(A)/P(B) = {tidy(num, 4)}/{tidy(den, 4)}이며, "
                             "P(B)는 두 경우의 합이다.")


def g_chain(r):
    a, b, c = r.choice([0.5, 0.4, 0.2]), r.choice([0.5, 0.3, 0.4]), r.choice([0.5, 0.2, 0.25])
    j = a * b * c
    q = f"P(A)={a}, P(B|A)={b}, P(C|A,B)={c}일 때 Probability Chain Rule로 구한 P(A,B,C)는?"
    return "chain_rule", q, f"{da(tidy(j, 4))}. 연쇄 법칙에 따라 P(A)×P(B|A)×P(C|A,B) = {da(f'{a}×{b}×{c}')}."


def g_condprob(r):
    pb = r.choice([0.4, 0.5, 0.8, 0.25])
    pab = round(pb * r.choice([0.25, 0.5, 0.75]), 4)
    q = f"P(A,B)={tidy(pab, 4)}, P(B)={pb}일 때 Conditional Probability P(A|B)는?"
    return "conditional_probability", q, f"{da(tidy(pab / pb, 3))}. P(A|B)=P(A,B)/P(B) = {da(f'{tidy(pab, 4)}/{pb}')}."


def g_idf(r):
    n = r.choice([100, 1000, 10000])
    df = r.choice([1, 10, 100, n])
    if df > n:
        df = n
    v = math.log10(n / df)
    q = f"문서 {n}개 중 어떤 단어가 {df}개 문서에 나올 때 IDF는? log10(N/df)를 쓴다."
    return "idf", q, f"{da(tidy(v))}. IDF = log10({n}/{df}) = {da(f'log10({tidy(n / df)})')}."


def g_tfidf(r):
    tf = r.choice([2, 3, 5])
    n, df = r.choice([(1000, 10), (100, 1), (10000, 100), (1000, 100)])
    idf = math.log10(n / df)
    q = f"한 문서에서 단어가 {tf}번 나오고, 문서 {n}개 중 {df}개에 나온다면 TF-IDF는? TF는 원시 횟수, IDF는 log10(N/df)다."
    return "tfidf", q, f"{da(tidy(tf * idf))}. TF {tf}에 IDF log10({n}/{df})={obj(tidy(idf))} 곱한다."


def g_cosine(r):
    a = [r.randint(0, 3) for _ in range(3)]
    b = [r.randint(0, 3) for _ in range(3)]
    if not any(a) or not any(b):
        a, b = [1, 2, 0], [2, 1, 1]
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    q = f"벡터 {wa(str(tuple(a)))} {tuple(b)}의 Cosine Similarity는?{r.choice(ROUND)}"
    return "cosine_similarity", q, (f"약 {da(r2(dot / (na * nb)))}. Dot Product {obj(str(dot))} 두 길이의 곱 "
                                    f"{ro(f'{r2(na)}×{r2(nb)}')} 나눈다.")


def g_dot(r):
    a = [r.randint(-2, 4) for _ in range(3)]
    b = [r.randint(-2, 4) for _ in range(3)]
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    terms = " + ".join(f"{x}×{y}" for x, y in zip(a, b, strict=True))
    q = f"벡터 {wa(str(tuple(a)))} {tuple(b)}의 Dot Product는 {r.choice(ASK)}"
    return "dot_product", q, f"{da(str(dot))}. 같은 위치 원소끼리 곱해 더한다: {terms}."


def g_memory(r):
    b = r.choice([1, 2, 7, 13])
    kind = r.choice(["fp32", "bf16", "mixed"])
    if kind == "fp32":
        q = f"매개변수 {b}B 모델의 FP32 가중치만 저장하는 데 필요한 메모리는? (1GB=10^9바이트)"
        return "mixed_precision", q, f"{da(f'{4 * b}GB')}. FP32는 매개변수당 4바이트이므로 {b}×10^9×4바이트다."
    if kind == "bf16":
        q = f"매개변수 {b}B 모델을 BF16 가중치로만 저장하면 메모리는 얼마인가? (1GB=10^9바이트)"
        return "bf16", q, f"{da(f'{2 * b}GB')}. BF16은 매개변수당 2바이트이므로 {b}×10^9×2바이트다."
    q = (f"매개변수 {b}B 모델을 AdamW Mixed Precision으로 학습할 때 BF16 가중치·BF16 기울기·FP32 마스터 "
         "가중치·FP32 m, v의 기본 메모리 합계는? (활성값 제외, 1GB=10^9바이트)")
    return "mixed_precision", q, f"{da(f'{16 * b}GB')}. 매개변수당 2+2+4+8=16바이트에 {b}B를 곱한다."


def g_lora(r):
    d_in, d_out, rank = r.choice([512, 1024, 2048, 4096]), r.choice([512, 1024, 2048, 4096]), r.choice([4, 8, 16])
    n = rank * (d_in + d_out)
    q = f"{d_out}×{d_in} 가중치 행렬에 Rank {rank} LoRA를 적용하면 학습할 매개변수 수는?"
    return "lora", q, (f"{da(f'{n:,}개')}. A는 {rank}×{d_in}, B는 {d_out}×{rank}이므로 "
                       f"{rank}×({d_in}+{d_out})다.")


def g_kv_cache(r):
    layers, heads, hd, seq = r.choice([24, 28, 32]), r.choice([2, 4, 8]), r.choice([64, 128]), r.choice([1024, 2048, 4096])
    by = 2
    total = 2 * layers * heads * hd * seq * by
    q = (f"층 {layers}개, KV Head {heads}개, Head 차원 {hd}, 시퀀스 길이 {seq}, BF16일 때 "
         "한 시퀀스의 KV Cache 크기는 몇 MiB인가?")
    return "kv_cache", q, (f"{da(f'{total / 2**20:g}MiB')}. Key와 Value 2개×층×Head×차원×길이×2바이트 = "
                           f"{total:,}바이트다.")


PROB_SETS = [[0.5, 0.3, 0.15, 0.05], [0.4, 0.3, 0.2, 0.1], [0.6, 0.2, 0.15, 0.05],
             [0.45, 0.35, 0.15, 0.05], [0.35, 0.3, 0.25, 0.1]]


def g_top_p(r):
    probs = r.choice(PROB_SETS)
    p = r.choice([0.6, 0.7, 0.8, 0.9])
    acc, keep = 0.0, []
    for x in probs:
        keep.append(x)
        acc += x
        if acc >= p - 1e-9:
            break
    tgt = keep[-1] if len(keep) > 1 else keep[0]
    ps = ", ".join(r2(x) for x in probs)
    q = (f"토큰 확률이 {ps}이고 p={p}일 때 Top-p Sampling 후보 집합에서 확률 {r2(tgt)}인 토큰의 "
         f"재정규화된 확률은?{r.choice(ROUND)}")
    return "top_p", q, (f"약 {da(r2(tgt / sum(keep)))}. 누적 확률이 처음 {p} 이상이 되는 상위 {len(keep)}개의 합 "
                        f"{ro(r2(sum(keep)))} {obj(r2(tgt))} 나눈다.")


def g_top_k(r):
    probs = r.choice(PROB_SETS)
    k = r.choice([2, 3])
    s = sum(probs[:k])
    ps = ", ".join(r2(x) for x in probs)
    q = f"토큰 확률이 {ps}일 때 k={k}인 Top-k Sampling에서 1위 토큰의 재정규화 확률은?{r.choice(ROUND)}"
    return "top_k", q, f"약 {da(r2(probs[0] / s))}. 상위 {k}개의 합 {ro(r2(s))} {obj(r2(probs[0]))} 나눈다."


def g_temperature(r):
    z1, z2 = r.choice([(2, 0), (1, 0), (3, 1)])
    t = r.choice([0.5, 2.0])
    a, b = z1 / t, z2 / t
    p = math.exp(a) / (math.exp(a) + math.exp(b))
    q = f"Logit이 ({z1}, {z2})이고 Temperature가 {tidy(t)}일 때 첫 번째 토큰의 확률은?{r.choice(ROUND)}"
    return "temperature", q, (f"약 {da(r2(p))}. Logit을 {ro(tidy(t))} 나눈 ({tidy(a)}, {tidy(b)})에 Softmax를 "
                              "적용한다.")


def g_residual(r):
    x, fx = r.randint(-5, 5), r.randint(-5, 5)
    if r.random() < 0.5:
        q = f"Residual Connection에서 입력 x가 {x}, 변환 결과 F(x)가 {fx}이면 출력 y는?"
        return "residual", q, f"{da(str(x + fx))}. y=F(x)+x이므로 F(x) {fx}에 입력 {obj(str(x))} 더한다."
    q = f"Residual Connection의 입력이 {x}, 출력이 {x + fx}일 때 F(x)는 {r.choice(ASK)}"
    return "residual", q, f"{da(str(fx))}. y=F(x)+x이므로 출력 {x + fx}에서 입력 {obj(str(x))} 뺀다."


def g_layernorm(r):
    v = r.choice([[1, 2, 3, 6], [2, 4, 6, 8], [0, 2, 4, 6], [1, 1, 3, 3]])
    mean = sum(v) / len(v)
    var = sum((x - mean) ** 2 for x in v) / len(v)
    if r.random() < 0.5:
        q = f"LayerNorm에서 벡터 {tuple(v)}의 평균과 분산은?"
        return "layernorm", q, (f"평균은 {tidy(mean)}, 분산은 {da(tidy(var))}. 분산은 평균과의 차이 제곱을 "
                                f"평균해 구한다.")
    rms = math.sqrt(sum(x * x for x in v) / len(v))
    q = f"RMSNorm에서 벡터 {tuple(v)}의 RMS는?{r.choice(ROUND)}"
    return "rmsnorm", q, f"약 {da(r2(rms))}. 제곱의 평균 {tidy(rms**2)}에 제곱근을 취하며, 평균은 빼지 않는다."


def g_gd(r):
    w, g, lr = r.choice([1.0, 0.5, 2.0]), r.choice([0.4, -0.2, 1.5, 3.0]), r.choice([0.1, 0.01, 0.5])
    nw = w - lr * g
    q = f"가중치 {w}, 기울기 {g}, Learning Rate {lr}일 때 Gradient Descent 한 번 뒤 가중치는?"
    return "gradient_descent", q, f"{da(tidy(nw, 4))}. w − η·g = {ro(f'{w} − {lr}×{g}')} 기울기 반대 방향으로 이동한다."


def g_relu(r):
    v = [r.randint(-3, 3) for _ in range(4)]
    q = f"입력 {tuple(v)}에 ReLU를 적용한 결과는?"
    out = tuple(max(0, x) for x in v)
    return "relu", q, f"결과는 {da(str(out))}. ReLU는 max(0, x)이므로 음수는 0으로, 양수는 그대로 둔다."


def g_macro_micro(r):
    tp1, fp1, tp2, fp2 = r.randint(40, 90), r.randint(1, 20), r.randint(1, 10), r.randint(1, 10)
    p1, p2 = tp1 / (tp1 + fp1), tp2 / (tp2 + fp2)
    if r.random() < 0.5:
        q = f"클래스 A는 TP {tp1}, FP {fp1}, 클래스 B는 TP {tp2}, FP {fp2}일 때 Macro-average Precision은?{r.choice(ROUND)}"
        return "macro_average", q, f"약 {da(r2((p1 + p2) / 2))}. 클래스별 Precision {wa(r2(p1))} {obj(r2(p2))} 같은 비중으로 평균한다."
    micro = (tp1 + tp2) / (tp1 + fp1 + tp2 + fp2)
    q = f"클래스 A는 TP {tp1}, FP {fp1}, 클래스 B는 TP {tp2}, FP {fp2}일 때 Micro-average Precision은?{r.choice(ROUND)}"
    return "micro_average", q, f"약 {da(r2(micro))}. TP와 FP를 먼저 합산해 {ro(f'{tp1 + tp2}/{tp1 + fp1 + tp2 + fp2}')} 계산한다."


def g_ap(r):
    rel = r.choice([[1, 0, 1, 0, 0], [0, 1, 1, 0, 1], [1, 1, 0, 0, 1], [0, 0, 1, 0, 1]])
    hits, precs = 0, []
    for i, x in enumerate(rel, 1):
        if x:
            hits += 1
            precs.append(hits / i)
    ap = sum(precs) / len(precs)
    marks = ", ".join("관련" if x else "무관" for x in rel)
    q = f"검색 결과 1~5위가 순서대로 {marks}일 때 Average Precision은?{r.choice(ROUND)}"
    return "average_precision", q, (f"약 {da(r2(ap))}. 관련 문서가 나온 순위의 Precision "
                                    f"{obj(', '.join(r2(p) for p in precs))} 평균한다.")


def g_interp(r):
    lam = r.choice([(0.5, 0.3, 0.2), (0.6, 0.3, 0.1), (0.7, 0.2, 0.1)])
    p = [r.choice([0.2, 0.1, 0.0, 0.4]), r.choice([0.3, 0.2, 0.1]), r.choice([0.05, 0.01, 0.02])]
    v = sum(a * b for a, b in zip(lam, p, strict=True))
    q = (f"{ro('λ=(' + ', '.join(map(str, lam)) + ')')} Trigram {p[0]}, Bigram {p[1]}, Unigram {p[2]} 확률을 "
         "Linear Interpolation하면?")
    return "interpolation", q, f"{da(tidy(v, 4))}. 각 확률에 λ를 곱해 더한다: {lam[0]}×{p[0]}+{lam[1]}×{p[1]}+{lam[2]}×{p[2]}."


def g_utf8(r):
    ko, en = r.choice([("가나", 2), ("한글", 2), ("모델", 2), ("토큰화", 3)]), r.choice(["AI", "NLP", "GPU", "LM"])
    n = 3 * ko[1] + len(en)
    q = f"문자열 '{ko[0]}{en}'를 UTF-8로 인코딩하면 몇 바이트인가?"
    return "utf8", q, f"{da(f'{n}바이트')}. 한글 음절은 3바이트씩 {ko[1]}자, ASCII 문자는 1바이트씩 {len(en)}자다."


def g_epoch(r):
    n, bs, ep = r.choice([1000, 3000, 5000, 4921]), r.choice([8, 16, 32]), r.choice([2, 3, 6])
    steps = math.ceil(n / bs)
    q = f"훈련 샘플 {n}개를 Mini-batch {ro(str(bs))} {ep} Epoch 학습하면 갱신은 모두 몇 번인가? 마지막 묶음도 갱신한다."
    return "epoch", q, f"{da(f'{steps * ep:,}번')}. 한 Epoch에 ⌈{n}/{bs}⌉={steps}번 갱신하고 {obj(str(ep))} 곱한다."


def g_embedding_params(r):
    v, d = r.choice([32000, 50000, 151936]), r.choice([768, 1024, 1536])
    q = f"어휘 크기 {v:,}, Embedding 차원 {d}인 Embedding 행렬의 매개변수 수는?"
    return "embedding", q, f"{da(f'{v * d:,}개')}. Embedding 행렬은 어휘 크기×차원 = {da(f'{v:,}×{d}')}."


def g_gqa(r):
    qh, kvh = r.choice([(32, 8), (16, 4), (12, 2), (28, 4)])
    q = f"Query Head {qh}개, KV Head {kvh}개인 GQA는 Multi-Head Attention보다 KV Cache가 몇 배 작은가?"
    return "gqa", q, f"{da(f'{qh // kvh}배')}. KV Cache는 KV Head 수에 비례하므로 {ro(f'{qh}/{kvh}')} 계산한다."


GENERATORS = [
    g_precision, g_recall, g_f1, g_accuracy, g_softmax, g_scaled_attention, g_sigmoid, g_bigram,
    g_laplace, g_add_k, g_perplexity, g_perplexity2, g_cross_entropy, g_nll, g_naive_bayes,
    g_bayes, g_chain, g_condprob, g_idf, g_tfidf, g_cosine, g_dot, g_memory, g_lora, g_kv_cache,
    g_top_p, g_top_k, g_temperature, g_residual, g_layernorm, g_gd, g_relu, g_macro_micro, g_ap,
    g_interp, g_utf8, g_epoch, g_embedding_params, g_gqa,
]


def judgment_rows(manual: list, concepts: dict, chk: Checker) -> tuple[list[dict], list]:
    rows, bad, seen = [], [], set()
    for i, (cid, verdict, q1, q2, ans) in enumerate(manual):
        lead = "아니다." if verdict == "no" else "그렇다."
        probs = (chk.answer(ans) + form_problems(q1, ans) + term_problems(ans, korean_names([cid], concepts))
                 + ([] if ans.startswith(lead) else [f"verdict must start with {lead}"]))
        if probs:
            bad.append((cid, verdict, probs))
            continue
        qs = [q1, q2]
        kv = korean_variant(q1, concepts[cid])
        if kv:
            qs.append(kv)
        for j, q in enumerate(qs):
            if norm(q) in seen:  # the same claim written for two related concepts
                continue
            seen.add(norm(q))
            rows.append({"qa_id": f"j-{cid}-{verdict}-{i}-{j}", "question_ko": q, "answer_preserved_ko": ans,
                         "concepts": [cid], "concept_id": cid, "question_type": "judgment",
                         "verdict": verdict, "aug": "judgment", "basis": "cku_v3_1",
                         "generator": {"tool": "claude-code", "model": "claude-opus-5-5"}})
    return rows, bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-gen", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if (OUT / "qa.jsonl").exists():
        raise SystemExit(f"{OUT}/qa.jsonl exists; never overwritten")
    concepts = {c["concept_id"]: c for c in json.loads(CONCEPTS.read_text())["concepts"]}
    manual = json.loads((OUT / "judgment_manual.json").read_text())
    chk = Checker([], [], [])
    jrows, bad = judgment_rows(manual, concepts, chk)
    for b in bad:
        print("judgment rejected:", b)

    rng = random.Random(args.seed)
    crows, seen = [], set()
    for gen in GENERATORS:
        made, tries = 0, 0
        while made < args.per_gen and tries < 50:
            tries += 1
            cid, q, a = gen(rng)
            if norm(q) in seen:  # the split check strips signs, so "-1" and "1" collide
                continue
            probs = chk.answer(a) + term_problems(a, korean_names([cid], concepts))
            if probs:
                print("calc rejected:", gen.__name__, probs, a)
                continue
            seen.add(norm(q))
            crows.append({"qa_id": f"c-{gen.__name__[2:]}-{made}", "question_ko": q, "answer_preserved_ko": a,
                          "concepts": [cid], "concept_id": cid, "question_type": "calculation",
                          "aug": "calculation", "basis": "generated_arithmetic",
                          "generator": {"tool": "judgment_calc_qa", "function": gen.__name__, "seed": args.seed}})
            made += 1

    ev = load_eval()
    gold = [json.loads(line) for line in GOLD.read_text().splitlines() if line.strip()]
    guard = Checker([g["question"] for g in gold],
                    [it["question_ko"] for it in ev.values() if it.get("split") != "gold_qa"], [])
    rows, dropped = [], collections.Counter()
    for r in jrows + crows:
        q = r["question_ko"]  # imperative calculation questions get the same similarity guard
        p = guard.question(q if q.endswith("?") else q + "?")
        if p:
            dropped[p[0][:12]] += 1
            continue
        rows.append(r)
    with (OUT / "qa.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "judgment_claims": len(manual), "judgment_rejected": len(bad),
        "judgment_rows": sum(r["question_type"] == "judgment" for r in rows),
        "verdicts": collections.Counter(r.get("verdict") for r in rows if r["question_type"] == "judgment"),
        "calculation_rows": sum(r["question_type"] == "calculation" for r in rows),
        "generators": len(GENERATORS), "per_gen": args.per_gen, "seed": args.seed,
        "dropped_questions": dropped,
        "sha256": hashlib.sha256((OUT / "qa.jsonl").read_bytes()).hexdigest(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

