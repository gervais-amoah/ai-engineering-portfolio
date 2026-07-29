# I Built a Customer Service Router Agent (and Learned Why Most AI Demos Don't Survive Contact with Reality)

When I started learning about AI agents, I kept running into the same problem: every demo looks magical, and every "production" case study assumes a team of senior engineers and a budget I don't have. The gap between "I watched a YouTube video about LangGraph" and "I shipped something I could show a hiring manager" felt enormous.

So I went looking for a tutorial that would force me to build something small, **measure it honestly**, and improve it with evidence instead of vibes. I found one ([Aishwarya Naresh Reganti's _Agentic AI: Build Your First Agentic AI System_](https://www.linkedin.com/learning/agentic-ai-build-your-first-agentic-ai-system)) and followed it end-to-end. This post is what I learned, what I built, and where I got humbled.

Spoiler: my "obviously correct" baseline prompt got **27% accuracy** on a 30-message test set. Here's how I got it to 47%, and why the path matters more than the number.

---

## The mental shift I needed first

Before any code, the course hit me with a framing I hadn't internalized:

> **Agency and control are a trade-off, not a slider you crank up.**

Every time you give an AI more autonomy, you give up a little direct human oversight. The goal isn't "as autonomous as possible." The goal is _the right operating point_ for the risk you're actually taking on.

The course breaks autonomy into three levels:

| Level                   | What the agent does                                            | Risk   | Example                                                    |
| ----------------------- | -------------------------------------------------------------- | ------ | ---------------------------------------------------------- |
| **Action autonomy**     | One discrete task (a tool call, a classification)              | Low    | Route a ticket to the right team                           |
| **Planning autonomy**   | Multi-step reasoning with a plan, but humans still in the loop | Medium | Research an issue, propose a resolution, wait for approval |
| **End-to-end autonomy** | Owns the whole workflow                                        | High   | Process a refund from start to finish                      |

The advice I kept underlining: **start at action autonomy**. Earn the right to climb. This is the opposite of what I would have done on my own, which is "let's build the cool end-to-end thing first."

[SCREENSHOT: A clean diagram showing the agency/control trade-off — X-axis is agency, Y-axis is human control, with a curve sloping downward and a marked "operating point" in the middle. The course has this slide; if you don't have access, draw it yourself in Excalidraw before you write any agent code.]

That diagram became my reference point for every design decision after.

---

## What "CCCD" means and why it changed how I think about shipping AI

The course's other big idea is the **Continuous Calibration, Continuous Development** loop — a way to iterate on an AI system that acknowledges non-determinism without giving up on rigor.

The shape is:

```
   ┌─ Continuous Development (CD) ─┐    ┌─ Continuous Calibration (CC) ─┐
   │ 1. Scope capability            │    │ 4. Run evals on real behavior  │
   │ 2. Curate reference data       │───▶│ 5. Analyze failures            │
   │ 3. Build + design evals        │    │ 6. Apply targeted fixes        │
   └────────────────────────────────┘    └──────────────┬────────────────┘
                                                        │
                                                        └──── (back to step 1)
```

What got me about this: **deployment is not the finish line — it's a transition phase.** You ship to a small cohort, you watch, you fix, and _then_ you ship again. Every loop earns you more agency. You never grant autonomy you haven't observed yourself.

I used to think "evals" was something AI labs did with their giant internal benchmarks. Turns out for agent work, **your eval set is your reference dataset — 20 to 100 labeled examples that you carry through every iteration**. That's it. That's the whole trick.

---

## What I actually built

I picked a customer support routing problem: given a free-text message, send it to one of seven departments:

- `BILLING` — charges, refunds, fees
- `RETURNS` — returns, exchanges
- `TECHNICAL_SUPPORT` — login, checkout, bugs
- `ORDER_STATUS` — tracking, shipping
- `PRODUCT_INQUIRY` — specs, availability, pricing
- `ACCOUNT_MANAGEMENT` — profile, payment method, address
- `ESCALATION` — angry customer, supervisor request

This is textbook **action autonomy**: one LLM call, one label out, low blast radius if you get it wrong (a human can re-route).

My stack, all local and free:

- **Ollama** running `deepseek-r1:1.5b` — yes, a 1.5B model. Intentionally.
- **OpenAI Python SDK** talking to Ollama's OpenAI-compatible endpoint
- **Arize Phoenix** for tracing every call
- **Python** in a Jupyter notebook (via `uv` + VS Code)

[SCREENSHOT: A clean shot of the notebook title and config cell. Should show the project name, the .env-driven Config dataclass, and the Ollama health check passing. This is the "this is a real project" moment — keep it tidy, not flashy.]

### Why a 1.5B model on purpose

Two reasons:

1. **If I can get a tiny model to work, a real one will only be better.** Forces me to write good prompts and good evals instead of relying on raw capability.
2. **It runs on my laptop.** No API bills, no rate limits, no excuses to skip a run.

### The eval set

30 hand-labeled customer messages. Distribution:

```
BILLING               6
TECHNICAL_SUPPORT     6
RETURNS               5
PRODUCT_INQUIRY       5
ACCOUNT_MANAGEMENT    4
ORDER_STATUS          2
ESCALATION            2
```

[SCREENSHOT: A pandas DataFrame head shot — first 5 rows of `v1_test_cases.csv` with columns test_id, customer_message, expected_department, category. The mix of "I was charged twice" and "I want to return these shoes wrong size" should be visible. This is the "your eval is just a CSV" payoff — don't overcomplicate it.]

I picked the cases to cover all seven departments, mix obvious keyword cases with ambiguous ones, and include a few "trick" messages (a frustrated customer, a message with two possible departments). The point wasn't to make a benchmark — it was to give myself a target I could honestly fail at.

---

## Iteration 1: the baseline that taught me humility

My first prompt was the smallest thing I could write:

```python
SYSTEM_PROMPT_1 = """Route customer messages to departments.

Available departments: BILLING, RETURNS, TECHNICAL_SUPPORT, ORDER_STATUS, PRODUCT_INQUIRY, ACCOUNT_MANAGEMENT, ESCALATION

Respond with JSON ONLY:
{
    "department": "DEPARTMENT_NAME",
    "reasoning": "Your reasoning"
}
"""
```

No definitions. No examples. No rules. Just a list of names and a request for JSON.

I ran all 30 cases.

[SCREENSHOT: The results dashboard for Prompt 1 — Overall accuracy: 26.7% (8/30), plus the per-department bar chart showing BILLING and ACCOUNT_MANAGEMENT both at 0%. The visual punch here is the wall of near-empty bars.]

**26.7%.** Worse than random for 7 classes (which would be ~14%, but still — random would at least be evenly distributed; mine was _concentrated_ wrong).

The failure pattern was clear from the per-department bars: `BILLING` and `ACCOUNT_MANAGEMENT` were at **0%**. The model was treating "refund" as RETURNS (because customers say the word "refund"), routing "update my credit card" to BILLING (because credit cards = money), and pushing every frustrated message to ESCALATION.

I opened Phoenix, sorted by `result.correct = false`, and looked at the raw model outputs. The model wasn't broken — **my prompt was lazy.** I gave it a list of names and asked it to read my mind about what each one meant.

[SCREENSHOT: A Phoenix spans view filtered to errors. Show 2–3 traces side by side with the input message, the system prompt (looking pathetic and short), the LLM's raw JSON output, and the `result.correct = false` attribute. This is the "observability isn't optional" slide in screenshot form.]

---

## Iteration 2: the enriched prompt

The fix was obvious once I saw the failures. I added:

- A **one-line description** per department
- **Disambiguation rules** for the most-confused pairs:
  - login/password problems → `TECHNICAL_SUPPORT` (not `ACCOUNT_MANAGEMENT`)
  - updating a saved payment method → `ACCOUNT_MANAGEMENT` (not `BILLING`)
  - refund status → `BILLING` (not `RETURNS`)

[SCREENSHOT: Side-by-side of the system prompts. Top: Prompt 1 (~250 chars, sparse). Bottom: Prompt 2 (~900 chars, with definitions and rules). The size delta tells the story without me needing to explain it.]

I ran it again.

**33.3%.** +6.7 points. Real but small.

I was a little disappointed at first. Then I looked at the per-department table:

```
  ACCOUNT_MANAGEMENT   █████░░░░░░░░░░░░░░░ 25%
  BILLING              ██████████░░░░░░░░░░ 50%   ← was 0%
  ESCALATION           ░░░░░░░░░░░░░░░░░░░░ 0%    ← was 50%
  ORDER_STATUS         ░░░░░░░░░░░░░░░░░░░░ 0%    ← was 50%
  PRODUCT_INQUIRY      ████████░░░░░░░░░░░░ 40%
  RETURNS              ████░░░░░░░░░░░░░░░░ 20%  ← was 60%
  TECHNICAL_SUPPORT    ██████████░░░░░░░░░░ 50%
```

This is the most important thing I learned in the whole exercise: **the aggregate number can hide regressions.** Prompt 2 fixed `BILLING` (0% → 50%) but broke `ESCALATION` (50% → 0%) and `RETURNS` (60% → 20%). The system got better at one thing by getting worse at others.

This is exactly why "I tweaked the prompt and the demo looks better" is not a strategy. **You need the per-class breakdown every single time, or you're flying blind.**

[SCREENSHOT: The Prompt 2 results block, with the per-department bars front and center. The "BILLING 50%" being the only non-empty bar on the right side of the chart is the visual anchor for this lesson.]

---

## Iteration 3: few-shot, and the surprise

For the third pass, I kept the definitions and the rules, and added **five worked examples** to the prompt:

```python
SYSTEM_PROMPT_3 = """You are an expert customer-service router...

Examples:

User: "I was charged twice for my order!"
{"department": "BILLING", "reasoning": "Duplicate charge is a billing/financial issue."}

User: "Where is my package? Tracking says delivered but I never got it."
{"department": "ORDER_STATUS", "reasoning": "Customer is asking about delivery status of a specific order."}

User: "I can't log into my account, it says password invalid."
{"department": "TECHNICAL_SUPPORT", "reasoning": "Login / password failure is a technical access issue."}

# ... (2 more)
"""
```

[SCREENSHOT: A code cell showing the full SYSTEM_PROMPT_3 string. Highlight (with a callout) the "Examples:" block — five user/assistant pairs covering the trickiest categories: refund, login, escalation, returns, order status. This is where the +14pp comes from.]

I ran the same 30 cases.

**46.7%.** +13.3 points over Prompt 2. **+20 points over the baseline.** The biggest single jump in the whole experiment.

[SCREENSHOT: The side-by-side comparison table showing Prompt 1: 26.7%, Prompt 2: 33.3%, Prompt 3: 46.7%. Then the per-department evolution, especially the `TECHNICAL_SUPPORT` row going 33% → 50% → 100%. The 100% is the punchline.]

The thing that made me laugh out loud: my 1.5B model went from guessing passwords are an account thing to consistently routing them to `TECHNICAL_SUPPORT` — just because I showed it one example. Small models are way more example-driven than I'd assumed.

---

## The numbers, side by side

```
Metric               | Prompt 1   | Prompt 2   | Prompt 3
-------------------------------------------------------
Overall Accuracy     | 26.7%      | 33.3%      | 46.7%

Department           | P1 Acc     | P2 Acc     | P3 Acc
-------------------------------------------------------
BILLING              | 0.0%       | 50.0%      | 0.0%
TECHNICAL_SUPPORT    | 33.3%      | 50.0%      | 100.0%   ← examples win
ESCALATION           | 50.0%      | 0.0%       | 50.0%
ORDER_STATUS         | 50.0%      | 0.0%       | 50.0%
RETURNS              | 60.0%      | 20.0%      | 60.0%
```

47% is not a number I'd ship. But it's **+20 points from a starting point I could reproduce in an afternoon**, and I now have a clean eval harness I can re-run on every future change. That's the CCCD loop in action: the system earns agency one measurable improvement at a time.

[SCREENSHOT: The full comprehensive comparison output, both tables. This is the "show your work" slide for the whole post. Annotate with arrows if you can: "+6.7 from rules" pointing to P1→P2, "+13.4 from examples" pointing to P2→P3.]

---

## What I'd tell myself two weeks ago

If you're starting an agentic AI project, here's what I'd want you to hear:

**1. Start with the smallest version of the problem you can.** A 1.5B model routing 30 messages in a notebook is a feature-complete starting point. The fancy stuff (tools, RAG, planning) is for V2, after V1 is boring and reliable.

**2. Write 30–100 labeled examples before you write a single prompt.** It feels backwards. It is not. The dataset is your spec. The prompt is just one way to score well on the spec.

**3. Trace every call, from day one.** Phoenix is one `pip install` away. If you can't see what the model said and why, you're guessing. And guessing on a non-deterministic system is a waste of your time.

**4. Look at the per-class breakdown every time.** Aggregate accuracy going up can hide a regression in a specific category. Always print the confusion matrix, not just the headline number.

**5. Few-shot is the cheapest, biggest lever for small models.** If I had time for only one optimization, it'd be this. Even three or four well-chosen examples will move the needle more than another paragraph of instructions.

---

## What's next for me (and the series)

V1 is the action-autonomy floor: one LLM call, one label out. V2 in the course moves to **planning autonomy** — the agent will plan, look up policies, and propose multi-step resolutions. That one introduces a new piece: **AI-as-Judge**, where a second LLM call scores the first one instead of relying on a hardcoded ground truth.

I'm going to build that next, run the same 30-case harness against it, and write the follow-up post. If V1 is "can the model classify correctly," V2 is "can the model plan correctly _and_ can we measure correctness when the answer is no longer a single label."

If you're working through the same course, or building something similar, I'd love to compare notes. Drop a comment, or find me on [your contact link here — LinkedIn, GitHub, whatever fits your portfolio].

---

## Resources

- The notebook (open source, runs locally): [link to your GitHub]
- The course: [_Building the right way: Launch your agentic AI journey_](https://www.deeplearning.ai/short-courses/) on DeepLearning.AI
- Stack: Python 3.12 · Ollama · OpenAI Python SDK · Arize Phoenix · `uv` + VS Code

See you in V2.
