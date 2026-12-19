from data.v3.matched_gold import benchmark_hit

FAM = ["ARC", "MMLU", "HellaSwag", "CommonsenseQA", "AGNews", "SST"]


def test_hits_and_non_hits():
    assert benchmark_hit("arc-arc-easy", FAM) == "ARC"
    assert benchmark_hit("agnews", FAM) == "AGNews"
    assert benchmark_hit("mmlu_train", FAM) == "MMLU"
    assert benchmark_hit("search_api", FAM) is None
    assert benchmark_hit("typed_decisions", FAM) is None
