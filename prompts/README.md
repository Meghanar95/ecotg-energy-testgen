# Prompts

All prompts used in the experiments, rendered from the templates in `scripts/gen.py`
(the functions `prompt_for`, `coverage_prompt`, `mutant_prompt`, `residual_prompt`, `fresh_prompt`,
the `SYSTEM` string and the repair message in `llm_generate`). Angle brackets mark the parts filled in per
function. Up to 10 surviving mutants are listed; a gap type with nothing left is left out of the prompt.

| File | Used by |
|---|---|
| `0_system.txt` | System message of every LLM call |
| `1_base_suite_G2-G4_and_EcoTG_base.txt` | First suite of G2–G4, of the base LLM suite of EcoTG, G6 and G7 |
| `2_coverage_feedback_round_G6.txt` | Each feedback round of G6 (coverage feedback, CF) |
| `3_mutation_feedback_round_G7.txt` | Each feedback round of G7 (mutation feedback, MF) |
| `4_EcoTG_residual_round.txt` | EcoTG residual round (Fig. 2 of the paper) |
| `5_EcoTG_fresh_suite_fallback.txt` | EcoTG fresh-suite fallback (budgets of two or more rounds) |
| `6_repair_message.txt` | Follow-up message of every repair call |
