# ADR-0003: An independent verifier re-derives every claim from source

The agent's conclusion for a criterion is a claim, not a fact. The verifier re-reads cited resources
directly from the FHIR store (never from the agent's context), checks they belong to the patient, and
evaluates the typed policy predicate on exactly those resources. Negative claims ("not met") are
verified by the verifier's own exhaustive search. Rejections become feedback pinned in the next context;
after `max_attempts` the criterion is escalated, and an escalated run can never auto-deny (it pends for
human review). Benchmark: the rule baseline makes unsafe approvals on ~60% of cases without the verifier
and none with it.
