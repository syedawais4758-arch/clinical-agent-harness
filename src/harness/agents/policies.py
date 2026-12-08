"""Action-selection policies.

The harness enumerates the legal next actions; a policy only *chooses*. This is
constrained decoding at the action level: a model can never emit a malformed
tool call, call a tool outside its scopes, or cite a resource it has not seen.

  NaiveRulePolicy  - keyword-matching baseline: falls for refuted/provisional/stale evidence
  HFScoringPolicy  - local Hugging Face causal LM; scores each candidate by length-normalised
                     log-likelihood given the assembled context (no free-form generation)
  ClaudePolicy     - Anthropic API with structured output selecting a candidate index
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import torch

SYSTEM = (
    "You are a utilization-management nurse reviewing a prior authorization request against payer policy. "
    "Work one criterion at a time. First retrieve evidence with a search. Then conclude: 'met' only if a "
    "CONFIRMED, ACTIVE record with a qualifying code is in the look-back window (refuted or provisional records "
    "do not count); 'not_met' if the search shows no qualifying record; 'insufficient' if only provisional "
    "evidence exists. Therapy must add up to the minimum number of weeks inside the look-back window. "
    "If the verifier gave feedback, follow it."
)


@dataclass
class Action:
    kind: str                     # tool | assess
    text: str                     # what the model scores
    tool: str | None = None
    args: dict = field(default_factory=dict)
    status: str | None = None
    cited: list[str] = field(default_factory=list)


@dataclass
class Choice:
    action: Action
    scores: list[float]
    probs: list[float]


class Policy(Protocol):
    name: str

    def choose(self, context: str, candidates: list[Action]) -> Choice: ...


def _softmax(x: list[float]) -> list[float]:
    m = max(x)
    e = [math.exp(v - m) for v in x]
    return [v / sum(e) for v in e]


class NaiveRulePolicy:
    name = "naive-rules"

    def choose(self, context: str, candidates: list[Action]) -> Choice:
        tried = {line.split("'")[1] for line in context.splitlines() if line.startswith("VERIFIER FEEDBACK") and "'" in line}
        # exhaust targeted searches first, then conclude "met" whenever anything matched by code
        order = [c for c in candidates if c.kind == "tool" and "code_prefix" in c.args]
        for status in ("met", "not_met", "insufficient"):
            order += [c for c in candidates if c.status == status and status not in tried]
        pick = (order or candidates)[0]
        scores = [1.0 if c is pick else 0.0 for c in candidates]
        return Choice(pick, scores, _softmax(scores))


class HFScoringPolicy:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"hf:{model_name}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32).to(self.device).eval()

    def prompt(self, context: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": context + "\n\nWhat is the single best next action?"}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "NEXT ACTION: "

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    @torch.inference_mode()
    def choose(self, context: str, candidates: list[Action]) -> Choice:
        prompt_ids = self.tok(self.prompt(context), add_special_tokens=False)["input_ids"]
        cand_ids = [self.tok(c.text, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id] for c in candidates]
        seqs = [prompt_ids + ci for ci in cand_ids]
        L = max(map(len, seqs))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits.float()
        logp = torch.log_softmax(logits[:, :-1], -1)
        scores = []
        for i, ci in enumerate(cand_ids):
            start = len(prompt_ids) - 1
            tgt = torch.tensor(ci, device=logp.device)
            lp = logp[i, start : start + len(ci)].gather(-1, tgt[:, None]).squeeze(-1)
            scores.append(float(lp.mean()))   # length-normalised log-likelihood
        best = max(range(len(candidates)), key=scores.__getitem__)
        return Choice(candidates[best], scores, _softmax(scores))


class ClaudePolicy:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic
        from pydantic import BaseModel

        class Pick(BaseModel):
            choice: int
            rationale: str

        self._pick = Pick
        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def choose(self, context: str, candidates: list[Action]) -> Choice:
        menu = "\n".join(f"{i}. {c.text}" for i, c in enumerate(candidates))
        resp = self.client.beta.messages.parse(
            model=self.model, max_tokens=4000, system=SYSTEM, output_format=self._pick,
            output_config={"effort": "low"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": f"{context}\n\nCANDIDATE ACTIONS:\n{menu}\n\nReturn the index of the best action."}],
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            raise RuntimeError(f"no usable choice (stop_reason={resp.stop_reason})")
        k = resp.parsed_output.choice
        if not 0 <= k < len(candidates):
            raise ValueError(f"choice {k} out of range")
        scores = [1.0 if i == k else 0.0 for i in range(len(candidates))]
        return Choice(candidates[k], scores, _softmax(scores))
