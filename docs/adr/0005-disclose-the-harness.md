# ADR-0005: Report results with the harness manifest

The same model weights perform very differently under different harnesses (verifier, context policy,
action space, retry budget). Every run stores a manifest (agent policy, decoding, context budget/tiers,
verifier, attempts, scopes, tools, policy hash) and its hash; benchmark results are emitted per
manifest. Comparisons across agents are only made at equal manifest except for the agent field.
