from ktide.train_data.matrix_qa import fill, has_final, plan


def test_has_final_reads_korean_english_and_digits():
    assert has_final("말뭉치") is False
    assert has_final("형태소") is False
    assert has_final("정규화(Normalization)") is False  # reads the Korean part
    assert has_final("임베딩") is True
    assert has_final("LSTM") is True  # 엠
    assert has_final("BERT") is False  # 티
    assert has_final("Word2Vec") is True  # 벡
    assert has_final("Attention") is True
    assert has_final("Softmax") is False
    assert has_final("T5") is False  # 오
    assert has_final("GPT-3") is True  # 삼


def test_fill_picks_particles():
    assert fill("{t}{란} 무엇인가?", "Attention") == "Attention이란 무엇인가?"
    assert fill("{t}{란} 무엇인가?", "BERT") == "BERT란 무엇인가?"
    assert fill("{t}{를} 쓰는 이유는?", "LSTM") == "LSTM을 쓰는 이유는?"
    assert fill("{t}{가} 없으면 어떻게 되는가?", "Softmax") == "Softmax가 없으면 어떻게 되는가?"


def test_plan_holds_out_gold_pairs_and_empty_fields():
    cards = {
        "a": {"mechanism_ko": "x", "limitations_ko": "y"},
        "b": {"mechanism_ko": "", "limitations_ko": ""},
    }
    keys = plan(cards, held_out={("a", "definition"), ("a", "reason")})
    assert "a:definition" not in keys and "a:purpose" not in keys
    assert {"a:mechanism", "a:advantage", "a:limitation", "a:consequence"} <= set(keys)
    assert "b:mechanism" not in keys and "b:limitation" not in keys
    assert "b:definition" in keys
