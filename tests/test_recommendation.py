def test_spelling_mistake_is_matched(model):
    row, _ = model.match("Tab. Alpah 500 1-0-1")[0]
    assert model.df.name[row] == "Alpha 500 Tablet"


def test_unknown_medicine(model):
    assert model.match("zzzzqqqq") == []


def test_similar_record_found(model):
    results = model.recommend(0)
    assert [r["name"] for r in results] == ["Beta 500 Tablet"]


def test_no_result(model):
    assert model.recommend(2) == []
