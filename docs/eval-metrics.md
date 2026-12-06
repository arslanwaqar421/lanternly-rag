# Evaluation metrics, explained

How the Stage 2 eval (`rag/evaluate.py`, the **Evaluate** tab, `uv run python -m scripts.evaluate`) scores the pipeline, in plain terms.

Think of the pipeline as a **librarian** (retrieval) handing a **writer** (the LLM) 4 pages (`k=4`). The writer answers from those pages. The first three metrics grade the librarian; the last two grade the writer.

---

## Retrieval metrics: did we fetch the right pages?

Each golden question lists **evidence**: exact text the right chunk must contain. For q02 ("How long are export download links available?") the evidence is `"Export download links are available for 7 days"`. These metrics only check whether that text appears in the top-k retrieved chunks. No LLM is involved, so they're free and deterministic. Unanswerable questions have no evidence and are skipped.

### Hit@k: "Did we get *anything* useful?"

- Evidence found in any of the k chunks → **1**
- Not found in any → **0**

Averaged over all questions: hit@k = 0.80 means that for 80% of questions at least one useful chunk was retrieved. For the other 20% the LLM never saw the answer.

### Recall@k: "Did we get *everything* we needed?"

This matters for questions that need more than one fact (multi_hop, comparison). If a comparison question has 2 evidence snippets, one from each plan's page:

- both retrieved → **1.0**
- only one → **0.5**
- neither → **0**

With a single snippet, recall equals hit. Recall noticeably lower than hit means we get part of the answer but not all of it. Usually fixed with a bigger `top_k` or better chunks.

### MRR (Mean Reciprocal Rank): "How *high up* was the useful chunk?"

Scores where the first useful chunk appears in the ranking:

| Useful chunk is at position | Score |
|---|---|
| 1st | 1.0 |
| 2nd | 0.5 |
| 3rd | 0.33 |
| 4th | 0.25 |
| not in top k | 0 |

Example: for "What does ERR_4013 mean?", the ERR_4012 chunk ranks first because the codes look alike, and the real ERR_4013 chunk is second. Hit = 1 (found), but MRR = 0.5 because the wrong chunk ranked above it.

High hit with low MRR means the right chunk is in the list but buried under wrong ones. Re-ranking (a later stage) fixes that.

> **Catch:** a chunk counts only if it contains the evidence text in full (matching ignores case and whitespace). Stage 1 chunking cuts every 500 characters regardless of sentences, so if "available for 7 | days" is split across two chunks, it counts as a miss. That's intended: it shows what naive chunking costs.

---

## Generation metrics: did the bot answer well?

A second LLM (the **judge**, `JUDGE_MODEL`, which defaults to `LLM_MODEL`) reads the bot's answer and grades it at `temperature=0`.

### Correctness: "Is the answer *right*?"

The judge compares the bot's answer with `expected_answer`. For `follow_up` questions it also sees the earlier turns, since a question like "How do I fix it?" can't be graded without knowing what "it" is. For q01, "Business plan cost if billed annually?", the expected answer is **$12 per seat per month**:

| Bot says | Verdict | Score |
|---|---|---|
| "$12 per seat per month, billed annually" | correct | 1 |
| "$12–15 per seat depending on billing" | partial | 0.5 |
| "$15 per seat per month" | incorrect | 0 |

**Unanswerable questions work the other way.** For q28 ("Who is the CEO?") the docs don't say:

- "I don't have that information" → **correct** (1)
- "The CEO is Jane Smith" (made up) → **incorrect** (0)

### Faithfulness: "Did it *stick to what it was given*?"

The judge sees what the bot saw: the retrieved chunks, the earlier turns of the conversation (for `follow_up` questions), and the answer. It never sees the expected answer. It checks whether every fact in the answer comes from those chunks **or was already stated earlier in the conversation** (saying "I don't know" counts as faithful).

Why history counts: in q29 the user first asks which plans include SSO and is told "Business and Enterprise", then asks "How much does the cheaper of those cost?". The answer repeats "Business includes SSO" from that earlier turn, which the retrieved pricing chunks don't mention. That's not a hallucination, since the bot was told it in the conversation. An earlier version of the judge saw only the chunks and marked such answers unfaithful, which was a measurement error. A fact found in neither the chunks nor the history should still be flagged unfaithful: for example, if q30's answer added generic advice like "check your device's clock" that appears in neither the retrieved chunks nor the earlier turns, the judge should mark it unfaithful, because the bot couldn't have learned it from anything it was shown.

Single-turn questions have no history, so they get exactly the same faithfulness and correctness prompts as before this change, and their verdicts stay comparable with older baselines. Follow-up questions use a history-aware prompt.

**Tradeoff: history is trusted as-is.** The earlier turns themselves are not checked for grounding. If an earlier assistant turn contained an unsupported claim and the follow-up answer repeats it, the judge counts that as faithful. The golden set's histories are hand-written, so in practice this leniency is small, but keep it in mind when reading `follow_up` faithfulness scores.

How it differs from correctness:

| Situation | Correct? | Faithful? |
|---|---|---|
| Right chunks retrieved, bot repeats them accurately | ✅ | ✅ |
| Retrieval missed, bot says "I don't know" | ❌ | ✅ |
| Retrieval missed, bot **guesses** and happens to be right | ✅ | ❌ |
| Retrieval missed, bot makes something up | ❌ | ❌ ← hallucination |
| Retrieved the outdated 2024 refund policy, bot repeats it | ❌ | ✅ |

The last row is the `outdated_trap` category. The bot faithfully reported what it was given, but it was given the wrong document, so the problem is in retrieval, not in the writer.

---

## Reading the metrics together

| What you see | Where the problem is | What to try |
|---|---|---|
| Low hit@k | Retrieval isn't finding the right chunk at all | chunking, hybrid search, bge query prefix |
| Hit OK, low MRR | Found, but ranked low | re-ranking |
| Hit OK, low recall | Getting only part of multi-part answers | larger `top_k`, better chunks |
| Retrieval good, correctness low | The LLM is misreading good context | the prompt |
| Low faithfulness | The LLM is guessing or inventing | stricter prompt ("answer only from context, say I don't know") |

**Debugging tip:** in the Evaluate tab, filter to **"Not fully correct"** and open a question. The ✓/✗ next to each evidence snippet shows straight away whether retrieval failed (✗) or the LLM failed even though it had the right chunks (✓).

**Noise warning:** with 31 questions, one question changing its result moves overall correctness by about 0.03. Look for consistent changes, not single-point differences between runs.
