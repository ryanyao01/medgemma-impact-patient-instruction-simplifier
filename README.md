# Patient Instruction Simplifier (MedGemma)

Rewrites clinician-written instructions into one plain-language sentence a patient can follow, using Google's open-weight medical model **MedGemma** (`google/medgemma-4b-it`).

Built in one month for a Kaggle hackathon on Google's Health AI Developer Foundations (HAI-DEF) models, February 2026.

## The problem

Clinical instructions are precise but often hard for patients to read:

> *"Administer PO BID with meals."*

Limited health literacy is linked to medication errors, poor adherence and avoidable readmissions. Clinicians rarely have time to rewrite every instruction, and privacy rules often rule out sending patient text to cloud-hosted models. This project explores whether a **locally deployable** medical model can do the rewrite without changing the medical meaning.

## How it works

1. A clinician-written instruction goes in.
2. MedGemma receives it through a structured chat template with:
   - a system prompt: one short, friendly sentence; no options, no explanations, no extra advice
   - three few-shot examples showing the target style
3. Generation is deterministic (`do_sample=False`, up to 60 new tokens), so the same input always gives the same output.
4. One patient-friendly sentence comes out.

## Example

**Input** (a dense clinical note):

> Pt presents s/p episodic cephalalgia w/ intermittent photophobia and nonspecific malaise. … Recommend conservative mgmt: optimize PO intake, sleep hygiene, PRN NSAIDs w/ GI precautions. RTC if sx persist >72 hrs, escalate in frequency/intensity, or assoc w/ focal neuro deficits. ED precautions reviewed.

**Output:**

> Please drink plenty of fluids, practice good sleep hygiene, and take NSAIDs as needed for headaches, but see a doctor if your headaches don't improve within 72 hours or if they get worse.

The output keeps the key actions and the 72-hour return rule, but drops the GI precautions and the emergency warning signs, which shows why a clinician still needs to review every rewrite.

## Run it

The notebook runs on Kaggle (GPU recommended).

1. Accept the MedGemma terms on Hugging Face.
2. Store a Hugging Face token as a Kaggle Secret (Add-ons → Secrets) named `HF_TOKEN` (which was deleted to prevent anyone accessing), and log in with it. Never paste the token into the notebook.
3. Run `medgemma-usage-of-hai-def-models.ipynb` top to bottom.

Main libraries: `transformers`, `huggingface_hub`, `accelerate`, `torch`.

## Safety

This tool does **not** give medical advice, change doses, diagnose, or add recommendations. It only rewrites existing instructions, and every output should be reviewed by a healthcare professional before reaching a patient.

## Limitations

- **Small, informal evaluation.** Three of the four test inputs are the same as the few-shot examples in the prompt, so those outputs mainly show the model copying the examples. Only the clinical note is a real test. A proper evaluation needs a held-out set of instructions and clinician review.
- **Meaning can be lost.** As in the example above, a one-sentence limit can drop warnings that matter.
- No automated readability scoring, no multilingual support, no EHR integration.

## Future work

- A held-out test set with clinician ratings for accuracy and completeness
- Readability targets (for example, grade 6) with automatic scoring
- Multilingual output
- Batch processing of discharge summaries

