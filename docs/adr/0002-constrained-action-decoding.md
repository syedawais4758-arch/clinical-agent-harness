# ADR-0002: The harness enumerates actions; the model only ranks them

**Context.** Free-form tool calling from small local models produces malformed JSON, invented tools
and invented resource ids, failure modes unrelated to clinical reasoning that dominate small-model error.

**Decision.** At every step the harness enumerates the legal candidates (in-scope searches not yet run;
conclusions citing only resources already retrieved). `HFScoringPolicy` scores each candidate by
length-normalised log-likelihood under the causal LM given the assembled context and picks the argmax:
constrained decoding at the action level. Claude can be plugged in through the same interface
(structured output returning a candidate index).

**Consequences.** Malformed or out-of-scope actions are impossible by construction; the benchmark
measures *judgement*, not formatting. The candidate menu itself is part of the harness and is disclosed
in the manifest.
