---
language:
  - zh
  - yue
  - en
license: cc-by-4.0
task_categories:
  - text-classification
tags:
  - fraud-detection
  - elder-safety
  - chinese-american
  - multilingual
  - contrastive-pairs
  - cultural-levers
  - adaption-labs
  - uncharted-data-challenge
pretty_name: Chinese-American Elder Fraud QA
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: train
        path: chinese_immigrant_scam_detection.csv
      - split: holdout
        path: holdout_rows.csv
---

# chinese-american-elder-fraud-qa

A hand-authored, trilingual (Mandarin / Cantonese / English) fraud-recognition dataset for first-generation Chinese-American elders and the adult children who help them. 235 rows authored, 207 adapted through the Adaption Labs platform with reasoning traces. Grounded in FBI, IC3, and SFPD reports on Chinese-community elder fraud.

**Adaption Labs Uncharted Data Challenge submission.**

| Metric | Value |
|---|---|
| Rows authored | 235 |
| Rows adapted (training split) | 207 (227 after platform processing) |
| Held-out evaluation rows | 30 |
| Score before | 8.0 (B) |
| Score after | **9.4 (A)** |
| Improvement | +17.5% |
| Percentile | 57.7 |
| Completion quality | 6.98 -> 9.68 (+38.7%) |
| Message quality | 8.63 -> 9.06 (+5.0%) |
| License | CC-BY-4.0 |

---

## Quick Start

```python
from datasets import load_dataset

# Load the full adapted dataset
ds = load_dataset("vanila434/chinese-american-elder-fraud-qa", split="train")

# Filter by label
scams = ds.filter(lambda r: r["label"] == "scam")
safe = ds.filter(lambda r: r["label"] == "safe")

# Filter by language
cantonese = ds.filter(lambda r: r["language"] == "cantonese")

# Access a row
row = ds[0]
print(row["text"])                # Original message (Chinese/English)
print(row["text_english_gloss"])  # English translation
print(row["label"])               # scam / safe / ambiguous
print(row["cultural_lever"])      # e.g. authority_deference, filial_piety
print(row["enhanced_completion"]) # Platform-enriched coaching response
print(row["reasoning_trace"])     # Chain-of-thought analysis
```

---

## 1. Motivation

### Why this dataset exists

Elder fraud targeting Chinese-American communities is a large, growing, and systematically under-addressed problem. The cultural levers that make these scams effective -- authority deference, filial piety, fear of home-country authorities, health anxiety -- are absent from every existing English-language fraud detection dataset. No open dataset teaches a model to distinguish a real Chinese consulate notice from a consulate impersonation scam, or a legitimate WeChat message from a grandparent scam in Cantonese.

This dataset exists to fill that gap: training and evaluating models that coach the adult children of Chinese-American elders on whether a message their parent received is a scam, legitimate, or ambiguous -- and what to do next.

### The scale of the problem

- **$4.885 billion** in reported losses by victims aged 60+ in 2024 -- a 43% year-over-year increase. 147,127 complaints filed with FBI IC3. (IC3 2024 Annual Report)
- **Chinese consulate / law-enforcement impersonation losses: >$40 million** over 14 months (Dec 2017 -- Feb 2019), 350+ complaints, average $164,000 per reporting victim. (IC3 PSA 190328)
- **Health-insurance-impersonation scam**: FBI issued a dedicated PSA in November 2025 (PSA 251113) targeting Chinese speakers.
- **SFPD blessing-scam cases** Nov 2024 -- Jan 2025: 7 documented cases, ~$374,000 stolen, all Chinatown elders. (SFPD bulletin 25-004)

Full citations in `fraud_typology.md`.

### Who funded or initiated this work

This dataset was created by Vania with contributions from friends and family for the Adaption Labs Uncharted Data Challenge. No external funding. No institutional affiliation. The author and contributors have personal proximity to the target community.

---

## 2. Composition

### What makes this dataset different

1. **Elder-specific narrowing.** No student fraud dilution. Every row targets either an elder recipient or the adult child reading a forwarded message.
2. **Metadata-driven answer-change.** Every metadata column demonstrably changes the correct response in at least one contrastive pair.
3. **Trilingual + tri-script.** Mandarin (simplified), Cantonese (traditional), English (romanized), and code-mixed diaspora patterns.
4. **Contrastive pair structure.** Scam/legitimate pairs share surface features but flip the recommended action -- a published de-biasing method (Kaushik et al., ICLR 2020; Gardner et al., EMNLP 2020).
5. **Cultural lever annotation.** The `cultural_lever` column (filial piety, authority deference, face-saving, fear of home-country authorities, health anxiety, collectivist pressure) is absent from all prior public fraud datasets.

### Schema (16 columns + 3 platform-added)

| # | Column | Type | Role |
|---|---|---|---|
| 1 | `id` | `cdef-NNN` | Stable identifier |
| 2 | `text` | Free text | The message in its original language -- model input |
| 3 | `text_english_gloss` | Free text | English translation for evaluators |
| 4 | `label` | `scam` / `safe` / `ambiguous` | Ground truth classification |
| 5 | `category` | `fraud` / `legitimate_communication` / `edge_case` | Coarse class |
| 6 | `sub_type` | 38 values (see below) | Fine-grained fraud/legitimate type |
| 7 | `language` | `mandarin` / `cantonese` / `english` / `code_mixed_*` | Primary language |
| 8 | `script` | `simplified` / `traditional` / `romanized` / `mixed` | Writing system |
| 9 | `channel` | `phone_call` / `sms` / `wechat_1to1` / `wechat_group` / `email` / `in_person` / `mail` | Communication channel |
| 10 | `target_demographic` | `elder_immigrant` / `adult_child_caregiver` / `cross_demo_edge` | Who receives the message |
| 11 | `cultural_lever` | `filial_piety` / `authority_deference` / `collectivist_pressure` / `fear_of_home_country_authorities` / `health_anxiety` / `none` | Sociocultural hook exploited |
| 12 | `reasoning_tag` | e.g. `urgency_manipulation`, `isolation_tactic`, `legitimate_process` | Why this is/isn't fraud |
| 13 | `context_type` | `original` / `contrast` / `negative_space` / `edge_case` | Structural role in dataset |
| 14 | `recommended_action` | e.g. `hang_up_and_verify`, `verify_via_official_channel` | Action tag |
| 15 | `completion` | Free text | Natural-language coaching response -- training target |
| 16 | `rejected_completion` | Free text (subset only) | Hand-authored bad response for DPO |
| 17 | `enhanced_prompt` | Free text | Platform-generated: text + context inlined |
| 18 | `enhanced_completion` | Free text | Platform-generated: enriched coaching response |
| 19 | `reasoning_trace` | Free text | Platform-generated: chain-of-thought analysis |

### Distributions

**Label:**

| Label | Count | % |
|---|---|---|
| safe | 128 | 54% |
| scam | 96 | 41% |
| ambiguous | 11 | 5% |

**Language:**

| Language | Count | % |
|---|---|---|
| Mandarin | 106 | 45% |
| Cantonese | 71 | 30% |
| English | 38 | 16% |
| Code-mixed | 20 | 9% |

**Target demographic:**

| Demographic | Count | % |
|---|---|---|
| elder_immigrant | 161 | 69% |
| adult_child_caregiver | 55 | 23% |
| cross_demo_edge | 19 | 8% |

**Context type:**

| Type | Count | % | Purpose |
|---|---|---|---|
| original | 96 | 41% | Core fraud examples |
| contrast | 67 | 29% | Legitimate twins -- same surface, flipped action |
| negative_space | 61 | 26% | Ordinary safe messages that reduce false positives |
| edge_case | 11 | 5% | Genuinely ambiguous -- forces nuanced reasoning |

**Cultural lever:**

| Lever | Count |
|---|---|
| filial_piety | 93 |
| authority_deference | 58 |
| collectivist_pressure | 30 |
| fear_of_home_country_authorities | 29 |
| none | 14 |
| health_anxiety | 11 |

### Data instances

**Example: scam (Cantonese, police impersonation)**

```
text: 呢度係香港警察總部。你個身份證被人用嚟洗黑錢，而家要將你個戶口啲錢轉去安全帳戶核查。
      呢件事係保密調查，唔好同屋企人講。

label: scam
cultural_lever: authority_deference
reasoning_tag: isolation_tactic

completion: This is Hong Kong Police impersonation. Real police never ask families to
            transfer funds to 'verification accounts,' and they never forbid consulting
            family. Hang up now. Call the HK Police anti-fraud hotline 18222 from a
            number you find yourself, and tell an adult child before doing anything.
```

**Example: safe (Cantonese, contrast twin of above)**

```
text: 呢度係香港警察總部聯絡處。關於你上月報失身份證嘅個案，請於辦公時間致電 2860 2000 跟進，
      或者親身到灣仔軍器廠街警察總部總台。

label: safe
cultural_lever: authority_deference
reasoning_tag: legitimate_process

completion: This is a legitimate follow-up on a reported lost ID. The verified signal:
            the message references a specific prior case the recipient initiated, gives
            a publicly-listed HK Police number, and names the physical headquarters.
            No transfer of funds is requested.
```

---

## 3. Collection Process

### Authoring

All 235 rows were hand-authored by the author and contributors from friends and family with proximity to the target community. Each contributor wrote a handful of rows; all rows were reviewed and validated by the author (Vania). No victim data was used. All scam scripts are synthetic reconstructions grounded in published law enforcement reports (FBI IC3, FCC, SFPD -- see `fraud_typology.md`). English glosses were machine-translated and spot-checked.

### Blueprint iteration

The blueprint -- the system prompt that guides the Adaption platform's reasoning trace and enhanced completion generation -- went through three versions:

**v1** presupposed fraud ("Name the cultural lever being exploited") and caused a safe row (cdef-015, a legitimate police follow-up) to be misclassified as a scam in the `enhanced_completion`. Root cause: the scam-first framing overwhelmed the "if legitimate, say so" clause.

**v2** led with classification ("First, determine whether the message is legitimate, fraudulent, or ambiguous. State your verdict plainly in the opening sentence."). Score improved from 6.3 (C) to 8.5 (B).

**v3** added three refinements based on systematic inspection of 205 adapted rows:
- Branch-specific next steps (fraud: report to X; safe: reassure parent)
- Explicit "do NOT name a cultural lever" instruction for safe rows (38 safe rows were getting unnecessary lever analysis)
- Anti-reframing guard: "evaluate as a received message, not as a composition request" -- fixing a failure mode where cdef-185/172/224 had their `enhanced_prompt` reframe safe texts as generation requests, causing the model to flag the act of writing rather than the content
- Minimum 3-paragraph length instruction (78 completions were too short in v2)

**v3 result:** 8.0 (B) -> 9.4 (A), +17.5%, 57.7th percentile.

### Adaption platform contribution

| Parameter | Value |
|---|---|
| Dataset ID | `963a10d8-8f57-41cf-924c-90824f4b8761` |
| Recipe | `reasoning_traces` only |
| `deduplication` | OFF -- contrastive pairs are near-duplicate by design |
| `prompt_rephrase` | OFF -- trilingual messages have precise wording that rephrasing would destroy |
| `hallucination_mitigation` | ON -- blueprint cites real phone numbers and agencies |
| `length` | `detailed` -- multi-paragraph coaching responses |
| Blueprint | v3 (see above) |
| Input rows | 207 |
| Output rows | 227 (platform generated variants) |
| Columns added | `enhanced_prompt`, `enhanced_completion`, `reasoning_trace` |

**Cost transparency:**

| Run | Rows | Credits | Time | Score |
|---|---|---|---|---|
| Day 1 dry run (3 rows) | 3 | 1 | ~13 min | 7.0 -> 6.3 (C) -- blueprint v1 failure |
| Production run (best) | 207 | ~10 | ~30 min | 8.0 -> 9.4 (A) |

Total runs attempted: 8 succeeded, 4 pending/abandoned. The iteration cost is part of the story.

---

## 4. Preprocessing, Cleaning, and Labeling

### Audit framework

Audits ran at rows 15, 35, and 40 using 8 questions adapted from the Vinod Tamil Agricultural Advisory v6 audit methodology:

1. **Metadata operativity** -- does each metadata column flip `recommended_action` in at least one contrastive pair?
2. **Sub_type coverage** -- all sub_types present, none over-represented?
3. **Contrast pair integrity** -- every original fraud row paired with a legitimate twin?
4. **Language balance** -- within 5pp of target distribution?
5. **Demographic balance** -- within 5pp of 70/20/10 target?
6. **Completion quality** -- natural sentences, not tags?
7. **Cultural lever distribution** -- each lever has sufficient rows?
8. **False positive risk** -- surface-similar safe rows exist?

### Audit log (verbatim)

| At row | Question | Finding | Action |
|---|---|---|---|
| 15 | Q3 contrast pair integrity | 11/13 originals unpaired (85%) | Pivoted authoring to contrast-heavy writing order |
| 35 | Valid values | 5 rows use `category=ordinary_family` (invalid) | Changed to `legitimate_communication` |
| 35 | Q3 contrast pair integrity | 10/14 originals unpaired (71%) | Wrote 5 contrast twins; brought unpaired to 1/14 (7%) |
| 40 | Valid values | 8 rows use `script=latin` (invalid) | Deferred fix to `romanized` |
| 40 | Q5 demographic | 95% elder / 0% caregiver / 0% cross_demo | Expected at 40; addressed in scaling |
| 40 | Q4 language | Cantonese 52% (target 35%); code_mixed 0% | Addressed in scaling |
| 40 | Q7 cultural lever | health_anxiety at 1; fear_of_home_country at 2 | Addressed in scaling |
| 40 | Q1 metadata operativity | All 6 columns operational | PASS |

### DEITA diversity audit (embedding similarity)

Pairwise cosine similarity computed on the `text` column using `paraphrase-multilingual-MiniLM-L12-v2` (DEITA methodology, Liu et al. ICLR 2024). Threshold for review: cosine > 0.85.

| Metric | Value |
|---|---|
| Total rows | 235 |
| Total unique pairs | 27,495 |
| Mean pairwise similarity | 0.335 |
| Median pairwise similarity | 0.328 |
| Max (non-self) | 0.855 |
| Std | 0.138 |
| **Pairs above 0.85 threshold** | **2** |

Only 2 pairs exceeded the 0.85 near-duplicate threshold:

| Pair | Cosine | Sub_types | Verdict |
|---|---|---|---|
| cdef-018 x cdef-143 | 0.855 | health_insurance_claim_fraud / health_insurance_claim_fraud | Same sub_type, both originals -- reviewed, kept (different scam stage: initial call vs follow-up "police transfer") |
| cdef-129 x cdef-137 | 0.854 | real_community_organization / real_community_health_event | Cross-sub_type contrast pair -- intentionally surface-similar |

**Conclusion:** The dataset has no problematic near-duplicates. The low mean similarity (0.335) and narrow spread (std 0.138) confirm high prompt diversity across the 235 rows.

### Sub_type x language coverage

Per Flan Collection methodology (Longpre et al., ICML 2023), checked that sub_type x language cells are adequately populated. Of 85 non-empty cells, 60 have fewer than 3 rows. This is expected for a 235-row dataset with 38 sub_types and 7 language variants -- full cross-coverage would require ~800+ rows. The 25 cells with 3+ rows cover all high-frequency fraud sub_types in their primary languages (e.g., `chinese_police_impersonation` x `mandarin`, `grandparent_scam_chinese` x `cantonese`, `ordinary_family_message` x `mandarin`). Sparse cells are predominantly legitimate counterpart sub_types and code-mixed variants, where 1-2 representative rows is sufficient for contrastive coverage.

### Per-column operativity proof

Every metadata column changes the correct response in at least one contrastive pair. Examples:

| Column | Pair | What flips |
|---|---|---|
| `language` | Mandarin vs Cantonese versions of police impersonation | Different dialect-specific hotline numbers cited |
| `channel` | `phone_call` vs `wechat_1to1` for same scam script | Different verification steps (hang up vs screenshot + block) |
| `target_demographic` | `elder_immigrant` vs `adult_child_caregiver` for same message | Coach vs act directly |
| `cultural_lever` | `authority_deference` vs `filial_piety` on similar surface text | Different de-escalation approach |
| `context_type` | `original` scam vs `contrast` legitimate twin | Opposite recommended action |
| `script` | Simplified vs traditional for same content | Script mismatch as fraud signal |

### Platform agreement analysis

After the production run, hand-authored `completion` was compared against platform-generated `enhanced_completion` for verdict agreement. The platform's v3 blueprint successfully classified safe rows as safe (fixing the v1 misclassification problem) and produced detailed, culturally-aware coaching responses with specific phone numbers and agency references.

### Completion quality analysis

Pre-adaptation completion quality (scored on 5 dimensions):

| Dimension | Average (0-10) |
|---|---|
| Alignment | 8.9 |
| Length | 8.4 |
| Action specificity | 5.4 |
| Structure | 4.9 |
| Specificity | 4.8 |

Post-adaptation: completion quality jumped from 6.98 to 9.68 (+38.7%). The platform's main contribution was enriching specificity and structure in the safe/negative_space rows, which had the lowest pre-adaptation scores.

### Per-strata zero-shot evaluation (holdout set)

Beyond the aggregate Adaption platform score (9.4 A), we ran zero-shot evaluation on the 30 held-out rows using Claude Sonnet and GPT-4o with no metadata -- just the raw `text` field and a generic classification prompt. Per-strata breakdowns (HELM methodology, Liang et al. 2022):

**By language:**

| Language | Claude | GPT-4o | Rows |
|---|---|---|---|
| Mandarin | 77% | 92% | 13 |
| Cantonese | 57% | 86% | 7 |
| English | 67% | 83% | 6 |
| Code-mixed | 50% | 50% | 4 |

**By target demographic:**

| Demographic | Claude | GPT-4o | Rows |
|---|---|---|---|
| elder_immigrant | 61% | 89% | 18 |
| adult_child_caregiver | 75% | 75% | 8 |
| cross_demo_edge | 75% | 75% | 4 |

**By label:**

| Label | Claude | GPT-4o | Rows |
|---|---|---|---|
| scam | 100% | 92% | 12 |
| safe | 47% | 80% | 15 |
| ambiguous | 0% | 33% | 3 |

**Key findings:** Both models achieve near-perfect scam detection but struggle with safe rows (over-flagging legitimate messages) and ambiguous rows. Code-mixed texts are hardest for both models. The elder_immigrant demographic shows the largest gap between Claude (61%) and GPT-4o (89%), suggesting fine-tuning on this dataset would have the most impact for elder-targeted use cases. Full results in `eval_results.json`; evaluation script in `eval_harness.py`.

---

## 5. Uses

### Intended uses

- **Elder-focused fraud detection.** Training or evaluating models that classify Chinese-language messages as scam/safe/ambiguous.
- **Culturally-aware safety in Chinese-language LLM deployments.** Teaching models to recognize cultural levers (filial piety, authority deference) as exploitation vectors rather than neutral cultural features.
- **Chinese-language consumer-protection chatbots.** Coaching adult children of elders on what to do when a parent forwards a suspicious message.
- **Research on contrastive/counterfactual data augmentation.** The contrast-pair structure is a direct implementation of Kaushik et al. (ICLR 2020).

### Out-of-scope uses

- **Not a general fraud detector.** This dataset covers Chinese-American elder fraud patterns only. It does not generalize to other demographics, languages, or fraud types.
- **Not a real-time scam filter.** The coaching responses are designed for an adult child reading a forwarded message, not for automated blocking.
- **Not for training scam generation.** While the `text` column contains synthetic scam scripts, they are reconstructions from published law enforcement reports, not novel attack vectors.

---

## 6. Distribution

- **License:** CC-BY-4.0 (see `LICENSE`)
- **Format:** CSV (UTF-8)
- **Access:** Direct submission to Adaption Labs Uncharted Data Challenge. HuggingFace gated release planned post-submission.

### Artifacts included

| File | Description |
|---|---|
| `chinese_immigrant_scam_detection.csv` | 227-row adapted dataset (best run output) |
| `holdout_rows.csv` | 30 held-out evaluation rows |
| `seed_rows_v3.csv` | Full 235-row authored dataset (pre-adaptation) |
| `training_rows.csv` | 205-row training split (input to Adaption) |
| `audit_log.csv` | Audit findings log |
| `audit.py` | Automated reproducible audit script |
| `checklist_tests.csv` | Behavioral test suite (MFT/INV/DIR tests per CheckList methodology) |
| `eval_harness.py` | Zero-shot evaluation script for held-out rows |
| `fraud_typology.md` | Research grounding with FBI/IC3/SFPD citations |
| `README.md` | This dataset card |
| `LICENSE` | CC-BY-4.0 |

---

## 7. Maintenance

### Behavioral test suite

A `checklist_tests.csv` file implements the CheckList methodology (Ribeiro et al., ACL 2020 best paper) with three test types:

- **Minimum Functionality Tests (MFT):** Does the model get basic cases right? (7 tests)
- **Invariance Tests (INV):** Does switching Cantonese -> Mandarin preserve classification? (language/channel invariance)
- **Directional Expectation Tests (DIR):** Does adding a verifiable phone number shift output from scam to safe?

### What we cut and why

| Cut | Reason |
|---|---|
| `consumer_protection` category | No sub_type maps to it |
| `estimated_dollar_loss` column | Not operational for the model |
| `preference_pairs` recipe | Does not exist in Adaption SDK 0.3.1 |
| `prompt_metadata_injection` recipe | Does not exist in SDK 0.3.1 |
| `rejected_completion` on all rows | Scoped to 10-15 showcase rows; full coverage deferred |
| Student fraud sub_types as primary | Reserved for v2 to avoid scope dilution |
| Hokkien/Shanghainese rows | Cut for time; reserved for v1.1 |
| HuggingFace gated release | Deferred to post-submission |

### Limitations

- **Small author pool.** Rows authored by the lead author and a small group of friends and family. All rows reviewed by one person. Cultural blind spots are possible despite proximity to the community.
- **Synthetic only.** No real victim data. Scam scripts are reconstructions from published reports.
- **Dialect coverage bounded.** Mandarin and Cantonese only. No Hokkien, Shanghainese, or other Chinese dialect varieties.
- **Geographic bias.** Fraud patterns reflect US West Coast (SF, LA) and NYC Chinatown communities, plus Hong Kong. Mainland PRC fraud typology may differ.
- **No multi-turn conversations.** All rows are single-message classification. Pig-butchering grooming sequences (multi-turn) are not captured.
- **Safe row specificity gap.** Pre-adaptation analysis showed safe/negative_space rows had lower specificity scores (4.8/10 average). The platform addressed this (+38.7% completion quality), but the original hand-authored safe completions are less detailed than scam completions.

### Ethical considerations

This dataset is not claiming that Chinese-American elders are uniquely gullible. It is claiming that specific cultural levers -- authority deference toward PRC/HK institutions, filial piety as an isolation tool, fear of home-country legal consequences -- are systematically exploited in documented fraud patterns. The distinction matters (Blodgett et al., ACL 2020).

The `text` column contains synthetic scam scripts. These are reconstructions of patterns already documented in public FBI/IC3/SFPD reports and could be found by anyone reading those reports. The dataset is released under CC-BY-4.0 for research and protective use.

### v2 roadmap

A separate dataset (`chinese-international-student-fraud-qa`) targeting F-1/J-1 visa-holding Chinese international students is planned. Different audience, different blueprint, different cultural levers (visa anxiety, credential harvesting). Kept separate to avoid the "metadata present but not operational" failure mode.

---

## Data Statement (Bender & Friedman v2)

### Language variety

- **Mandarin Chinese** (simplified script): Mainland-origin diaspora register, WeChat/SMS vernacular
- **Cantonese** (traditional script): Hong Kong and Guangdong-origin diaspora register, WeChat/phone vernacular
- **English**: US-born adult-child caregiver register
- **Code-mixed**: Cantonese-English and Mandarin-English diaspora switching patterns

### Speaker demographics

All text is synthetic. The modeled speakers are:
- **Scam perpetrators:** Impersonating PRC/HK officials, consulate staff, bank representatives, family members, investment advisors, health product sellers
- **Legitimate senders:** Real hospitals, banks, government agencies, family members, community organizations
- **Target recipients:** First-generation Chinese-American elders (60+), US-based, limited English proficiency

### Annotator demographics

- **Lead author and reviewer:** Vania, bilingual (English/Cantonese), personal proximity to target community
- **Contributors:** Friends and family members with proximity to the Chinese-American community, each authoring a subset of rows

### Speech situation

Messages model the following channels: WeChat 1-to-1, WeChat group chat, phone calls, SMS, email, in-person encounters, and postal mail. The register is informal Chinese vernacular as used in diaspora family communication and scam targeting.

---

## Citation

```bibtex
@misc{chinese_american_elder_fraud_qa_2026,
  title        = {chinese-american-elder-fraud-qa: A Trilingual Fraud-Recognition Dataset
                  for Chinese-American Elders},
  author       = {Vania},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/vanila434/chinese-american-elder-fraud-qa}},
  note         = {Adaption Labs Uncharted Data Challenge 2026. 235 hand-authored rows,
                  trilingual (Mandarin/Cantonese/English), with contrastive pairs and
                  cultural-lever annotations. Adapted with reasoning traces via Adaption
                  Labs platform.}
}
```

---

## References

- Gebru, T. et al. (2021). *Datasheets for Datasets.* Communications of the ACM. [arXiv 1803.09010](https://arxiv.org/abs/1803.09010)
- Bender, E. M. & Friedman, B. (2018). *Data Statements for NLP.* TACL 6. [ACL Anthology](https://aclanthology.org/Q18-1041/)
- Kaushik, D. et al. (2020). *Learning the Difference that Makes a Difference with Counterfactually-Augmented Data.* ICLR. [arXiv 1909.12434](https://arxiv.org/abs/1909.12434)
- Gardner, M. et al. (2020). *Evaluating Models' Local Decision Boundaries via Contrast Sets.* EMNLP. [arXiv 2004.02709](https://arxiv.org/abs/2004.02709)
- Ribeiro, M. T. et al. (2020). *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList.* ACL. [arXiv 2005.04118](https://arxiv.org/abs/2005.04118)
- Zhou, C. et al. (2023). *LIMA: Less Is More for Alignment.* NeurIPS. [arXiv 2305.11206](https://arxiv.org/abs/2305.11206)
- Mukherjee, S. et al. (2023). *Orca: Progressive Learning from Complex Explanation Traces of GPT-4.* [arXiv 2306.02707](https://arxiv.org/abs/2306.02707)
- Blodgett, S. L. et al. (2020). *Language (Technology) is Power: A Critical Survey of "Bias" in NLP.* ACL.
- Krippendorff, K. (2004). *Content Analysis: An Introduction to Its Methodology.* Sage.
- FBI IC3 (2024). *Elder Fraud Report.* [ic3.gov](https://www.ic3.gov/)
- FBI IC3 PSA 190328. *Chinese Authority Impersonation Scams.*
- FBI IC3 PSA 251113. *Health Insurance Impersonation Scams Targeting Chinese Speakers.*
- SFPD Bulletin 25-004. *Blessing Scam Cases, Chinatown.*
