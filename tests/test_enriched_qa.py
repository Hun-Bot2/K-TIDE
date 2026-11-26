from ktide.train_data.enriched_qa import Terms

PARTICLES = {"은/는": "는", "이/가": "가", "을/를": "를", "과/와": "와", "으로/로": "로"}
RULES = {"LoRA": {"particles": PARTICLES}}


def test_projection_and_particle_repair():
    terms = Terms({"LoRA": "저랭크 적응"}, RULES)
    assert terms.fix_particles("LoRA은 가중치를 고정한다.") == "LoRA는 가중치를 고정한다."
    assert terms.to_korean("LoRA는 가중치를 고정한다.") == "저랭크 적응은 가중치를 고정한다."


def test_problems_flag_unknown_english_and_missing_topic_term():
    terms = Terms({"LoRA": "저랭크 적응"}, RULES)
    concept = {"canonical_term": "LoRA", "preserve_english": True}
    assert terms.problems("LoRA는 Adapter와 다르다.", concept) == [
        "목록에 없는 영어 표기를 한국어로 바꿀 것: Adapter"
    ]
    assert any("주제 용어" in p for p in terms.problems("저랭크 적응은 가볍다.", concept))
