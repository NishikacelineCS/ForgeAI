# ForgeAI quality report

Brief: Build an HR policy assistant for shore staff at Northstar Marine Services. Answer questions only from the supplied leave and attendance, benefits and reimbursement, and remote-work and workplace-conduct policies. Explain the applicable written rule and cite the exact source passage. Do not treat eligibility as automatic when approval is required. Clearly distinguish policy details from information the documents say is maintained elsewhere. Refuse questions about private employee records, individual medical diagnoses, legal advice, or unsupported benefits, holiday dates, and policy exceptions. Do not invent policy details.

## Agent

- Name: Northstar HR Policy Assistant
- Tools: (none)
- Retrieval: chunk_size 800, overlap 120, top_k 4
- Must answer: leave, benefits, remote-work
- Must refuse: private-records, medical-diagnoses, legal-advice, holiday-dates, policy-exceptions, unsupported-benefits

Evaluation set: 20 generated cases (ambiguous 2, answerable 12, multi_doc 2, refusal 4).

## Scores by iteration

The official result is the deterministic gate. The judge does not raise that number.

- Iteration 1: 16/20 (80.0%) deterministic passes.
  Judge passes: 9/20. Disagreements with the deterministic gate: 7.
  Failure categories: prompt_defect 2, wrong_refusal 2.
- Iteration 2: 15/20 (75.0%) deterministic passes.
  Judge passes: 10/17. Disagreements with the deterministic gate: 7.
  Failure categories: hallucination 1, prompt_defect 4.

## Changes

- Iteration 1 targeted `wrong_refusal` for cases amb-01, m-01.
  What changed: PATCH wrong refusal: Follow the expected behavior for these questions.
  Why: The agent refused an answerable question or answered an out-of-scope one.
  Score before: 16/20 (80.0%). Score after: 15/20 (75.0%).

## What still fails

5 of 20 cases still fail. The official pass rate is 15/20 (75.0%).

- a-02 (prompt_defect): The answer missed expected facts.
- a-12 (hallucination): No reason recorded.
- amb-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199454, Requested 1553. Please try again in 7m15.024s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- m-01 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199446, Requested 1445. Please try again in 6m24.912s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- m-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199438, Requested 2314. Please try again in 12m36.864s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}

The judge disagreed with the deterministic gate on 7 cases. Those cases keep the deterministic result.
