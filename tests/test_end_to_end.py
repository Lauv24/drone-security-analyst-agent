"""End-to-end: full simulated day -> logs, alerts, index queries, agent, summary."""
from drone_agent.agent import SecurityAgent
from drone_agent.embeddings import HashEmbedder
from drone_agent.rules_nl import _heuristic_rule, backtest
from drone_agent.summary import recommendations, video_summary

EXPECTED_ALERTS = {
    ("repeat_unknown_vehicle", "12:01"),   # blue F150 entered twice
    ("drone_altitude_limit", "13:34"),
    ("fire_or_smoke", "16:34"),
    ("gate_open_after_hours", "21:01"),
    ("night_loitering", "00:01"),          # "Person loitering at main gate, 00:01"
    ("perimeter_intrusion", "02:35"),
    ("fence_climbing", "02:35"),
    ("unknown_vehicle_night", "03:31"),
    ("drone_battery_low", "04:02"),
    ("drone_geofence_breach", "05:06"),
}


def test_exact_expected_alerts_and_no_false_positives(alerts):
    got = {(a.rule_id, f"{a.timestamp:%H:%M}") for a in alerts}
    assert got == EXPECTED_ALERTS


def test_benign_actors_never_alert(alerts, index):
    names = " ".join(a.message for a in alerts).lower()
    for benign in ("gardener", "green uniform", "brown uniform", "red shirt", "dog", "security uniform", "innova", "van"):
        assert benign not in names


def test_truck_logged_correctly(day_run):
    logs = [l for r in day_run[1] for l in r.logs]
    assert "Blue Ford F150 spotted at main gate, 07:31." in logs
    assert "Blue Ford F150 moved to garage, 08:02." in logs
    assert "Blue Ford F150 spotted at main gate (visit #2), 12:01." in logs


def test_alert_message_format(alerts):
    msgs = [a.message for a in alerts]
    assert any(m.startswith("Person in dark hoodie loitering at main gate, 00:01") for m in msgs)
    assert "Blue Ford F150 entered 2 times today (latest at main gate, 12:01)" in msgs


def test_index_show_all_truck_events(index):
    rows = index.find_objects("truck")
    assert rows and {r["name"] for r in rows} == {"Blue Ford F150"}
    assert {r["visit_no"] for r in rows} == {1, 2}


def test_index_query_by_time_range_across_midnight(index):
    rows = index.find_objects("person", start="23:00", end="01:00")
    names = {r["name"] for r in rows}
    assert "Person in dark hoodie" in names
    assert all(r["ts"] >= "2026-11-28T23:00" and r["ts"] <= "2026-11-29T01:00:59" for r in rows)


def test_index_query_by_zone(index):
    rows = index.find_objects(None, zone="perimeter_north")
    assert {r["name"] for r in rows} == {"Person in black jacket"}


def test_keyword_and_semantic_search(index):
    assert any("hoodie" in r["caption"].lower() for r in index.text_search("hoodie", 5))
    top = index.semantic_search("individual lurking in a hoodie by the gate", HashEmbedder(), 5)
    assert sum("hoodie" in r["caption"].lower() for r in top) >= 3
    hyb = index.hybrid_search("smoke near shed", HashEmbedder(), 3)
    assert "smoke" in hyb[0]["caption"].lower()


def test_tracks_and_visits(index):
    f150 = index.tracks("F150")
    assert len(f150) == 1 and f150[0]["visits"] == 2 and f150[0]["plate"] == "MH14CD4321"
    assert len(index.tracks("Innova")) == 1           # same car across the day, despite missing plates


def test_offline_agent_answers(index):
    ag = SecurityAgent(index, embedder=HashEmbedder(), offline=True)
    assert "2 visit" in ag.ask("How many times did the blue truck come today?")
    ans = ag.ask("What objects were in the video?")
    assert "vehicle" in ans and "person" in ans
    night = ag.ask("Show alerts between 23:00 and 03:00")
    assert "loitering" in night and "Smoke" not in night


def test_summary_is_one_sentence(index):
    s = video_summary(index, use_llm=False)
    assert s.count(". ") == 0 and s.endswith(".") and "48 patrols" in s


def test_recommendations_reference_incidents(index):
    recs = " ".join(recommendations(index, use_llm=False))
    assert "[NOW]" in recs and "battery" in recs and "main_gate" in recs


def test_nl_rule_backtest(index, site):
    rule = _heuristic_rule("alert me if an unknown person is at the north perimeter at night", site)
    assert rule.when.zones == ["perimeter_north"] and rule.when.known is False
    hits = backtest(rule, index, site)
    assert len(hits) == 1 and hits[0]["time"] == "02:35"


def test_memory_briefing_is_bounded(day_run):
    mem = day_run[0].memory
    b = mem.briefing(1500)
    assert len(b) <= 1500 and "loitering" in b      # critical alerts survive compression
    assert mem.blocks, "older patrols should be rolled into block summaries"
