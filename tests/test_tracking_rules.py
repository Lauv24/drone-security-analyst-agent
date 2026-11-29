"""Tracker (re-identification, visits, dwell) and rule engine unit tests."""
from datetime import datetime, timedelta

from drone_agent.models import Detection, Telemetry
from drone_agent.rules import RuleEngine, RuleSpec, WhenSpec, load_rules
from drone_agent.site import in_window, parse_hhmm
from drone_agent.tracker import Tracker

D = datetime(2026, 11, 28)


def at(h, m=0, day=0):
    return D + timedelta(days=day, hours=h, minutes=m)


def truck(plate=None, color="blue"):
    return Detection(category="vehicle", label="pickup", color=color, make="Ford", model="F150", plate=plate)


def hoodie():
    return Detection(category="person", label="person", attributes=["dark hoodie"], action="pacing")


# ---------------------------------------------------------------- tracker
def test_same_truck_with_and_without_plate_is_one_track(site):
    tr = Tracker(site)
    a = tr.observe(truck("MH14CD4321"), at(7, 31), "main_gate", 1)
    b = tr.observe(truck(None), at(8, 2), "garage", 2)
    assert a.track_id == b.track_id and b.zone_changed and not b.is_new_visit


def test_conflicting_colour_is_a_different_track(site):
    tr = Tracker(site)
    a = tr.observe(truck(), at(7), "garage", 1)
    b = tr.observe(truck(color="red"), at(7, 1), "garage", 2)
    assert a.track_id != b.track_id


def test_plate_learned_later_enriches_track(site):
    tr = Tracker(site)
    o = tr.observe(truck(None), at(7), "garage", 1)
    tr.observe(truck("MH14CD4321"), at(7, 1), "garage", 2)
    assert tr.tracks[o.track_id].plate == "MH14CD4321"


def test_departure_needs_two_observed_misses_then_new_visit(site):
    tr = Tracker(site)
    o = tr.observe(truck(), at(8), "garage", 1)
    assert tr.close_pass("garage", {o.track_id}, at(8, 1)) == []           # seen this pass
    assert tr.close_pass("garage", set(), at(8, 31)) == []                  # 1 miss: not yet gone
    ev = tr.close_pass("garage", set(), at(9, 1))                           # 2 misses: departed
    assert ev and ev[0].event_type == "departed"
    back = tr.observe(truck(), at(12), "main_gate", 9)
    assert back.track_id == o.track_id and back.visit_no == 2 and back.is_new_visit


def test_unobserved_zone_is_not_evidence_of_absence(site):
    tr = Tracker(site)
    o = tr.observe(truck(), at(8), "garage", 1)
    for k in range(5):
        tr.close_pass("backyard", set(), at(8, 10 + k))                     # other zones only
    assert not tr.tracks[o.track_id].departed


def test_dwell_accumulates_across_patrol_passes(site):
    tr = Tracker(site)
    tr.observe(hoodie(), at(23, 31), "main_gate", 1)
    tr.close_pass("main_gate", set(), at(23, 32))                           # (not seen in a later frame - 1 miss only)
    o = tr.observe(hoodie(), at(0, 1, day=1), "main_gate", 2)
    assert o.dwell_s == 30 * 60 and o.visit_no == 1


def test_known_vehicle_by_plate(site):
    tr = Tracker(site)
    o = tr.observe(Detection(category="vehicle", label="car", color="white", plate="MH12XY9876"), at(7), "garage", 1)
    assert o.known and "Innova" in o.known_name


# ---------------------------------------------------------------- rules
def test_time_window_wraps_midnight():
    s, e = parse_hhmm("22:00"), parse_hhmm("06:00")
    assert in_window(parse_hhmm("00:01"), s, e) and in_window(parse_hhmm("23:00"), s, e)
    assert not in_window(parse_hhmm("12:00"), s, e)


def run_rules(site, seq):
    eng = RuleEngine(load_rules(), site)
    tr = Tracker(site)
    out = []
    for det, ts, zone in seq:
        out += eng.evaluate_observation(tr.observe(det, ts, zone, 0))
    return out


def test_loitering_alert_at_midnight(site):
    alerts = run_rules(site, [(hoodie(), at(23, 31), "main_gate"), (hoodie(), at(0, 1, 1), "main_gate")])
    assert [a.rule_id for a in alerts] == ["night_loitering"]
    assert alerts[0].message.startswith("Person in dark hoodie loitering at main gate, 00:01")


def test_same_person_daytime_no_alert(site):
    assert run_rules(site, [(hoodie(), at(13, 1), "main_gate"), (hoodie(), at(13, 31), "main_gate")]) == []


def test_alert_fires_once_per_visit(site):
    seq = [(hoodie(), at(23, 31), "main_gate")] + [(hoodie(), at(0, m, 1), "main_gate") for m in (1, 2, 3)]
    assert len(run_rules(site, seq)) == 1


def test_known_guard_at_night_is_not_an_intruder(site):
    guard = Detection(category="person", label="person", attributes=["security uniform"])
    assert run_rules(site, [(guard, at(2, 0, 1), "backyard"), (guard, at(2, 30, 1), "backyard")]) == []


def test_unknown_person_at_perimeter_at_night(site):
    p = Detection(category="person", label="person", attributes=["black jacket"], action="climbing the fence")
    ids = {a.rule_id for a in run_rules(site, [(p, at(2, 35, 1), "perimeter_north")])}
    assert ids == {"perimeter_intrusion", "fence_climbing"}


def test_battery_alert_with_cooldown(site):
    eng = RuleEngine(load_rules(), site)
    def tel(t, b):
        return Telemetry(timestamp=t, lat=0, lon=0, x_m=10, y_m=10, altitude_m=35, battery_pct=b)
    a1 = eng.evaluate_telemetry(tel(at(4, 2), 19.8), False, "garage")
    a2 = eng.evaluate_telemetry(tel(at(4, 3), 18.0), False, "garage")       # within cooldown
    assert [a.rule_id for a in a1] == ["drone_battery_low"] and a2 == []


def test_custom_rule_spec_validation():
    r = RuleSpec(id="x", when=WhenSpec(categories=["animal"], zones=["backyard"]), message="{name} in {zone_name}")
    assert r.severity == "medium" and r.when.zones == ["backyard"]
