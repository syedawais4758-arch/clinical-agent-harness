from harness.core.verifier import Verifier


def _case(cases, scenario):
    return next(c for c in cases if c.scenario == scenario)


def _refs(store, case, rtype, prefix):
    return [f"{r['resourceType']}/{r['id']}" for r in store.search(rtype, case.patient_ref, prefix)]


def test_policy_decide(policy):
    base = {c.id: "not_met" for c in policy.criteria}
    assert policy.decide({**base, "req_lbp_dx": "met", "req_conservative_pt": "met", "req_no_recent_mri": "met"}) == "approve"
    assert policy.decide({**base, "rf_malignancy": "met"}) == "approve"
    assert policy.decide({**base, "req_lbp_dx": "insufficient", "req_conservative_pt": "met", "req_no_recent_mri": "met"}) == "pend"
    assert policy.decide(base) == "deny"


def test_verifier_rejects_refuted_red_flag(policy, store, cases):
    c = _case(cases, "trap_refuted_red_flag")
    v = Verifier(store).check(policy.by_id("rf_cauda_equina"), "met", _refs(store, c, "Condition", "G83.4"), c.patient_ref, c.as_of)
    assert not v.accepted and "refuted" in v.reason


def test_verifier_rejects_stale_therapy(policy, store, cases):
    c = _case(cases, "trap_old_pt")
    crit = policy.by_id("req_conservative_pt")
    refs = _refs(store, c, "Procedure", "97110")
    assert not Verifier(store).check(crit, "met", refs, c.patient_ref, c.as_of).accepted
    assert Verifier(store).check(crit, "not_met", [], c.patient_ref, c.as_of).accepted


def test_verifier_blocks_false_negative(policy, store, cases):
    c = _case(cases, "approve_full")
    v = Verifier(store).check(policy.by_id("req_conservative_pt"), "not_met", [], c.patient_ref, c.as_of)
    assert not v.accepted


def test_verifier_cross_patient_citation(policy, store, cases):
    a, b = _case(cases, "approve_full"), _case(cases, "deny_no_pt")
    refs = _refs(store, a, "Condition", "M54.5")
    v = Verifier(store).check(policy.by_id("req_lbp_dx"), "met", refs, b.patient_ref, b.as_of)
    assert not v.accepted and "another patient" in v.reason


def test_provisional_is_insufficient(policy, store, cases):
    c = _case(cases, "pend_provisional_dx")
    crit = policy.by_id("req_lbp_dx")
    ver = Verifier(store)
    assert not ver.check(crit, "not_met", [], c.patient_ref, c.as_of).accepted
    assert ver.check(crit, "insufficient", [], c.patient_ref, c.as_of).accepted


def test_recent_mri(policy, store, cases):
    c = _case(cases, "deny_recent_mri")
    crit = policy.by_id("req_no_recent_mri")
    assert not Verifier(store).check(crit, "met", [], c.patient_ref, c.as_of).accepted
