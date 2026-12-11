# ruff: noqa: E501  (answer templates are kept on one line so they read as sentences)
"""Calculation rows for v1.7: formula -> intermediate values -> result, every number computed here.

v1.6 answers put the value first ("0.67이다. ..."); on the user's diagnostic sets the model then
wrote a correct formula but a wrong final number (Challenge calculation 0/20). v1.7 answers
show the formula, the substituted intermediate value(s), and end with the result, so the result
token comes after the work. Calculation stays at about 5% of the new rows (user decision).
"""

from __future__ import annotations

import math
import random

from ktide.train_data.judgment_calc_qa import da, obj, ro, tidy, wa


def f2(x: float) -> str:
    return tidy(x, 2)


def res(x: float, nd: int = 2) -> str:
    """'약 0.58이다.' when rounded, '12다.' when exact."""
    t = tidy(x, nd)
    if abs(float(t) - x) < 1e-9:
        return da(t) + "."
    return "약 " + da(f"{x:.{nd}f}") + "."


def c_f1(r):
    p, rc = r.choice([0.6, 0.75, 0.9, 0.4, 0.8]), r.choice([0.3, 0.5, 0.6, 0.45])
    f = 2 * p * rc / (p + rc)
    q = r.choice([f"Precision {p}, Recall {rc}인 분류기의 F1 score는?", f"Recall이 {rc}이고 Precision이 {p}일 때 F1은 얼마인가?"])
    return "f1", q, f"F1 = 2PR/(P+R) = 2×{p}×{rc}/({p}+{rc}) = {tidy(2 * p * rc, 3)}/{tidy(p + rc, 3)}이므로 {res(f)}"


def c_precision(r):
    tp, fp = r.randint(6, 45), r.randint(2, 25)
    q = f"양성으로 예측한 것 가운데 맞은 것이 {tp}개, 틀린 것이 {fp}개라면 Precision은?"
    return "precision", q, f"Precision = TP/(TP+FP) = {tp}/({tp}+{fp}) = {tp}/{tp + fp}이므로 {res(tp / (tp + fp))}"


def c_recall(r):
    tp, fn = r.randint(6, 45), r.randint(2, 25)
    q = f"실제 양성 중 {tp}개를 찾고 {fn}개를 놓쳤다면 Recall은 얼마인가?"
    return "recall", q, f"Recall = TP/(TP+FN) = {tp}/({tp}+{fn}) = {tp}/{tp + fn}이므로 {res(tp / (tp + fn))}"


def c_accuracy(r):
    tp, tn, fp, fn = r.randint(10, 50), r.randint(10, 50), r.randint(1, 15), r.randint(1, 15)
    n = tp + tn + fp + fn
    q = f"TP {tp}, TN {tn}, FP {fp}, FN {fn}인 Confusion Matrix의 Accuracy는?"
    return "accuracy", q, f"Accuracy = (TP+TN)/전체 = ({tp}+{tn})/{n} = {tp + tn}/{n}이므로 {res((tp + tn) / n)}"


def c_softmax_temp(r):
    a, t = r.choice([(math.log(3), 1), (math.log(9), 2), (math.log(4), 2), (math.log(8), 3), (math.log(4), 1), (math.log(16), 2), (math.log(27), 3), (math.log(2), 1), (math.log(16), 4), (math.log(9), 1), (math.log(25), 2), (math.log(64), 3)])
    e = math.exp(a / t)
    la = f"ln {round(math.exp(a))}"
    q = f"두 logit이 {la}와 0이고 Temperature가 {t}일 때 첫 토큰의 Softmax 확률은?"
    return "temperature", q, f"logit을 {ro(str(t))} 나누면 {la}/{t}와 0이고, 지수화하면 {wa(tidy(e, 3))} 1이다. 확률은 {tidy(e, 3)}/({tidy(e, 3)}+1)이므로 {res(e / (e + 1))}"


def c_perplexity(r):
    ps = tuple(r.choice([0.5, 0.25, 0.2, 0.1, 0.125, 0.4]) for _ in range(3))
    prod = ps[0] * ps[1] * ps[2]
    pp = prod ** (-1 / 3)
    q = f"세 토큰의 조건부 확률이 차례로 {ps[0]}, {ps[1]}, {ps[2]}일 때 Perplexity는?"
    return "perplexity", q, f"문장 확률은 {ps[0]}×{ps[1]}×{ps[2]} = {tidy(prod, 5)}이고, PP = P^(-1/N) = {tidy(prod, 5)}^(-1/3)이므로 {res(pp)}"


def c_laplace(r):
    c, n, v = r.randint(0, 4), r.choice([20, 40, 90, 150]), r.choice([10, 30, 50])
    p = (c + 1) / (n + v)
    q = f"클래스 c의 전체 단어 수가 {n}, 어휘 크기가 {v}, 단어 w의 클래스 내 빈도가 {c}일 때 Laplace Smoothing을 적용한 P(w|c)는?"
    return "laplace_smoothing", q, f"P(w|c) = (count+1)/(N+V) = ({c}+1)/({n}+{v}) = {c + 1}/{n + v}이므로 {res(p, 4)}"


def c_bigram(r):
    a, b = r.randint(2, 9), r.randint(10, 40)
    q = f"말뭉치에서 '나는'이 {b}번, '나는 학생'이 {a}번 나왔다면 MLE Bigram 확률 P(학생|나는)은?"
    return "bigram", q, f"P(학생|나는) = C(나는 학생)/C(나는) = {a}/{b}이므로 {res(a / b)}"


def c_cross_entropy(r):
    p = r.choice([0.5, 0.25, 0.8, 0.1, 0.9, 0.05, 0.6, 0.7, 0.3, 0.4, 0.2, 0.95])
    q = f"정답 토큰에 모델이 확률 {obj(str(p))} 주었을 때 Cross-Entropy loss는(자연로그)?"
    return "cross_entropy", q, f"Cross-Entropy = −ln p(정답) = −ln {p}이므로 {res(-math.log(p))} 정답 확률이 클수록 loss가 작아진다."


def c_tfidf(r):
    tf, n, df = r.randint(1, 5), r.choice([100, 1000, 10000]), r.choice([1, 10, 100])
    idf = math.log10(n / df)
    q = f"단어가 문서에 {tf}번 나오고, 전체 문서 {n}개 중 {df}개 문서에 나온다면 TF-IDF는(log10, TF는 원빈도)?"
    return "tfidf", q, f"IDF = log10(N/df) = log10({n}/{df}) = {tidy(idf)}이고, TF-IDF = {tf}×{tidy(idf)}이므로 {res(tf * idf, 3)}"


def c_cosine(r):
    a, b = tuple(r.randint(-2, 4) for _ in range(2)), tuple(r.randint(-2, 4) for _ in range(2))
    if a == (0, 0) or b == (0, 0):
        a, b = (1, 2), (2, 1)
    dot = a[0] * b[0] + a[1] * b[1]
    na, nb = math.hypot(*a), math.hypot(*b)
    q = f"벡터 {a}와 {b}의 Cosine Similarity는?"
    return "cosine_similarity", q, f"내적은 {dot}, 노름은 {tidy(na)}와 {tidy(nb)}이다. cos = {dot}/({tidy(na)}×{tidy(nb)})이므로 {res(dot / (na * nb))}"


def c_sigmoid(r):
    k = r.choice([1, 2, 3, 4, 9, 19, 0.25, 0.5])
    z = math.log(k)
    txt = "0" if k == 1 else (f"ln {k}" if k >= 1 else f"−ln {round(1 / k)}")
    s = 1 / (1 + math.exp(-z))
    q = f"Logistic Regression의 점수 z가 {txt}일 때 Sigmoid 출력은?"
    return "sigmoid", q, f"σ(z) = 1/(1+e^(−z))이고 e^(−z) = {tidy(math.exp(-z), 3)}이다. 따라서 1/(1+{tidy(math.exp(-z), 3)})이므로 {res(s)}"


def c_scaled(r):
    d, dot = r.choice([16, 64, 4, 100, 25, 9, 36]), r.choice([6, 8, 12, 24, 30, 18, 4])
    q = f"d_k가 {d}이고 Query와 Key의 내적이 {dot}일 때 Scaled Dot-Product Attention의 점수는?"
    return "scaled_attention", q, f"점수 = q·k/√d_k = {dot}/√{d} = {dot}/{tidy(math.sqrt(d))}이므로 {res(dot / math.sqrt(d), 3)}"


def c_lora(r):
    d, k, rr = r.choice([(1024, 1024), (2048, 512), (4096, 4096), (1536, 1536)]) + (r.choice([4, 8, 16]),)
    q = f"{d}×{k} 가중치 행렬에 rank {rr} LoRA를 붙이면 학습할 매개변수는 몇 개인가?"
    return "lora", q, f"B는 {d}×{rr}, A는 {rr}×{k}이므로 r(d+k) = {rr}×({d}+{k}) = {da(f'{rr * (d + k):,}개')}."


def c_nb(r):
    pc1, pc2 = r.choice([(0.5, 0.5), (0.6, 0.4), (0.3, 0.7)])
    w1, w2 = r.choice([(0.2, 0.1), (0.05, 0.1), (0.3, 0.2)]), r.choice([(0.1, 0.3), (0.2, 0.2), (0.4, 0.1)])
    s1, s2 = pc1 * w1[0] * w2[0], pc2 * w1[1] * w2[1]
    win = "A" if s1 > s2 else "B" if s2 > s1 else "동점"
    q = (f"P(A)={pc1}, P(B)={pc2}이고, 두 단어의 확률이 클래스 A에서 {w1[0]}, {w2[0]}, 클래스 B에서 "
         f"{w1[1]}, {w2[1]}이다. Naive Bayes는 어느 클래스를 고르는가?")
    ans = (f"점수는 A가 {pc1}×{w1[0]}×{w2[0]} = {tidy(s1, 4)}, B가 {pc2}×{w1[1]}×{w2[1]} = {tidy(s2, 4)}이다. "
           + (f"따라서 {win}를 고른다." if win != "동점" else "두 점수가 같아 동점이다."))
    return "naive_bayes", q, ans


GENERATORS = [c_f1, c_precision, c_recall, c_accuracy, c_softmax_temp, c_perplexity, c_laplace,
              c_bigram, c_cross_entropy, c_tfidf, c_cosine, c_sigmoid, c_scaled, c_lora, c_nb]


def rows(per_gen: int = 12, seed: int = 17) -> list[tuple[str, str, str, str]]:
    """(generator, concept_id, question, answer), distinct questions per generator."""
    rng, out, seen = random.Random(seed), [], set()
    for g in GENERATORS:
        made = tries = 0
        while made < per_gen and tries < 200:
            tries += 1
            cid, q, a = g(rng)
            if q in seen:
                continue
            seen.add(q)
            out.append((g.__name__, cid, q, a))
            made += 1
    return out


__all__ = ["GENERATORS", "rows", "ro"]
