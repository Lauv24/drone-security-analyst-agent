"""Perception (text -> structured detections)."""
from collections import Counter

from drone_agent.perception.text_parser import parse_description


def one(text, cat):
    ds = [d for d in parse_description(text) if d.category == cat]
    assert len(ds) == 1, f"{text!r} -> {ds}"
    return ds[0]


def test_vehicle_full_attributes():
    d = one("Blue Ford F150 pickup truck parked at the garage, plate MH14CD4321", "vehicle")
    assert (d.color, d.make, d.model, d.label, d.plate) == ("blue", "Ford", "F150", "truck", "MH14CD4321")
    assert d.action == "parked"
    assert d.display_name() == "Blue Ford F150"


def test_model_and_label_normalisation():
    d = one("Entering near main gate: blue Ford F-150 pickup", "vehicle")
    assert d.model == "F150" and d.canonical_label() == "truck" and d.action == "entering"


def test_brief_example_frame_format():
    d = one("Frame 1: Blue truck at gate", "vehicle")
    assert d.color == "blue" and d.label == "truck"


def test_person_clothing_and_carrying():
    d = one("Man wearing brown uniform, carrying package, delivering a package", "person")
    assert "brown uniform" in d.attributes and "carrying package" in d.attributes
    assert d.display_name() == "Person in brown uniform"


def test_location_word_gate_is_not_a_gate_object():
    dets = parse_description("Person in dark hoodie pacing near the gate at main gate")
    assert [d.category for d in dets] == ["person"]


def test_gate_state():
    assert one("Gate left open", "structure").state == "open"
    assert one("Main gate shut", "structure").state == "closed"


def test_hazard():
    d = one("IR thermal view. Grey smoke rising near the shed", "hazard")
    assert d.label == "smoke" and d.color == "grey"


def test_empty_frame():
    assert parse_description("Area clear, nothing notable.") == []
    assert parse_description("Gate open, no one nearby")[0].category == "structure"


def test_multiple_objects_split():
    dets = parse_description("White van parked at the driveway; Person in red shirt ringing the doorbell at front door")
    assert Counter(d.category for d in dets) == Counter({"vehicle": 1, "person": 1})


def test_and_split_only_between_objects():
    dets = parse_description("A man in black jacket and a brown dog")
    assert {d.category for d in dets} == {"person", "animal"}


def test_climbing_action_kept_with_object():
    assert one("Figure in black jacket, climbing the fence", "person").action == "climbing the fence"


def test_parser_recall_precision_on_simulated_day(frames):
    """Category-level P/R of the parser against simulator ground truth over ~1000 frames.
    (Ground truth includes objects the simulator deliberately 'missed' and closed-gate
    states that are only mentioned half the time, so recall < 1 is expected.)"""
    tp = fp = fn = 0
    for f in frames:
        truth = Counter(t["category"] for t in f.truth if not (t["category"] == "structure" and t["state"] == "closed"))
        pred = Counter(d.category for d in parse_description(f.description)
                       if not (d.category == "structure" and d.state == "closed"))
        for c in set(truth) | set(pred):
            tp += min(truth[c], pred[c])
            fp += max(0, pred[c] - truth[c])
            fn += max(0, truth[c] - pred[c])
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    print(f"parser precision={precision:.3f} recall={recall:.3f} (tp={tp} fp={fp} fn={fn})")
    assert precision >= 0.98
    assert recall >= 0.90
