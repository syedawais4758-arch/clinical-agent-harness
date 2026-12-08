# ADR-0004: Minimum-necessary scopes and tiered context budgets

Scopes are derived from the policy (only resource types the criteria reference), mirroring SMART on
FHIR `patient/<Type>.read`. Tool results are projected to compact views before they enter context.
The context assembler packs pinned task/criterion/feedback first, then evidence for the current
criterion, closed-criteria summaries, then other evidence, evicting from the lowest tier to fit a token
budget measured with the policy model's own tokenizer. Context tokens and evictions are logged per step
so context pressure is measurable in ablations (budget 1200 vs 400).
