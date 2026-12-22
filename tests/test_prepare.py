from forcetrace.prepare import build
from forcetrace.storage import Development


def test_development_fold_reproduces_held_out_prediction(tmp_path):
    info = build(tmp_path)
    assert info["train_count"] == 102
    assert info["validation_fold"] == 1
    store = Development(tmp_path)
    prefix = store.fetch("E7K2", 1, 5)
    assert len(prefix) == 5
    assert (prefix[:, 2].min(), prefix[:, 2].max()) == (-222, -75)
    window = store.fetch("E7K2", 1, 15)
    assert (window[:, 2].min(), window[:, 2].max()) == (-406, -2)
    scores = store.predict(window)
    assert scores["bottom_collision"] == 0.65625
    assert scores["collision_in_part"] == 0.1625
    assert store.predict(prefix)["bottom_obstruction"] == 0.5125
