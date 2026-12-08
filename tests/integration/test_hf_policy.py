import pytest

pytestmark = pytest.mark.model


def test_hf_policy_scores_candidates():
    from harness.agents.policies import Action, HFScoringPolicy

    p = HFScoringPolicy("Qwen/Qwen2.5-0.5B-Instruct")
    cands = [Action("tool", 'CALL search_condition(code_prefix="M54.5")', "search_condition", {"code_prefix": "M54.5"}),
             Action("assess", "CONCLUDE req_lbp_dx = not_met", status="not_met")]
    ch = p.choose("CURRENT CRITERION [req_lbp_dx]: Documented low back pain diagnosis.\n"
                  "EVIDENCE FOR CURRENT CRITERION: none retrieved yet", cands)
    assert len(ch.scores) == 2 and abs(sum(ch.probs) - 1) < 1e-6
    assert p.count_tokens("hello world") > 0
