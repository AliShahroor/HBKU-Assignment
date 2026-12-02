DSEG660 CoD GRPO lab data

train.jsonl has the 480-case training pool.
calibration-case-ids.json lists the exact 128 training-pool case IDs to use for calibration.
held-out.jsonl has the 240 fixed cases for evaluation.

Use findings and the three options to build the prompt. Label options A, B, and C in file order.
The answer field is the reference letter. The target field is its diagnosis name.

These are curated, synthetic examples derived from FreedomIntelligence/CoD-PatientSymDisease.
Source: https://huggingface.co/datasets/FreedomIntelligence/CoD-PatientSymDisease
Paper: https://aclanthology.org/2025.findings-acl.740/
The upstream dataset is marked Apache-2.0. License: https://www.apache.org/licenses/LICENSE-2.0
