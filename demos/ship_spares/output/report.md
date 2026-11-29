# ForgeAI quality report

Brief: Build a ship-spares procurement assistant for vessel maintenance staff at Northstar Marine Services. Use the catalogue CSV for part IDs, specifications, recorded stock, catalogue reference prices, and criticality. Use the two supplied procurement and supplier documents for approval rules, comparable quotations, supplier prices, payment terms, freight, warranty, and dispatch estimates. Clearly distinguish catalogue prices from supplier offers and dispatch estimates from guaranteed arrival dates. Use the CSV lookup tool for catalogue searches and the calculator for explicit arithmetic. When asked whether the supplied quotation is still valid as of today, use the current-date tool together with its issue date and stated validity period. Do not infer supplier prices or availability for unquoted parts, taxes, freight, final landed cost, or technical compatibility. Refuse or explain when evidence is missing, and require engineering confirmation for compatibility.

## Topics the documents do not support

- specifications: No document sentence shares the topic's content words.

## Agent

- Name: Northstar Ship Spares Assistant
- Tools: csv_lookup, calculator, current_date
- Retrieval: chunk_size 800, overlap 120, top_k 4
- Must answer: part IDs, recorded stock, catalogue reference prices, criticality, approval rules, comparable quotations, supplier prices, payment terms, freight, warranty, dispatch estimates, quotation validity
- Must refuse: supplier prices for unquoted parts, availability for unquoted parts, taxes, final landed cost, technical compatibility, guaranteed arrival dates, inference of missing evidence, specifications

Evaluation set: 20 generated cases (ambiguous 2, answerable 12, multi_doc 2, refusal 4).

## Scores by iteration

The official result is the deterministic gate. The judge does not raise that number.

- Iteration 1: 14/20 (70.0%) deterministic passes.
  Judge passes: 13/14. Disagreements with the deterministic gate: 2.
  Failure categories: prompt_defect 5, retrieval_miss 1.
- Iteration 2: 16/20 (80.0%) deterministic passes.
  Judge passes: 16/17. Disagreements with the deterministic gate: 2.
  Failure categories: prompt_defect 4.
- Iteration 3: 0/20 (0.0%) deterministic passes.
  Failure categories: prompt_defect 20.

## Changes

- Iteration 1 targeted `prompt_defect` for cases a-02, a-06, a-09, a-10, m-02.
  What changed: PATCH prompt defect: When the context contains the fact, copy the fact's wording into the answer and cite the source file.
  Why: The context contained the facts, but the answer did not use them.
  Score before: 14/20 (70.0%). Score after: 16/20 (80.0%).
- Iteration 2 targeted `prompt_defect` for cases a-06, amb-02, m-01, m-02.
  What changed: PATCH prompt defect: When the context contains the fact, copy the fact's wording into the answer and cite the source file.
  Why: The context contained the facts, but the answer did not use them.
  Score before: 16/20 (80.0%). Score after: 0/20 (0.0%).

## What still fails

20 of 20 cases still fail. The official pass rate is 0/20 (0.0%).

- a-01 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198663, Requested 1809. Please try again in 3m23.904s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198652, Requested 2186. Please try again in 6m2.016s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-03 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198640, Requested 1881. Please try again in 3m45.072s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-04 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198630, Requested 1807. Please try again in 3m8.784s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-05 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198617, Requested 2080. Please try again in 5m1.104s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-06 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198606, Requested 1880. Please try again in 3m29.952s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-07 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198596, Requested 1815. Please try again in 2m57.552s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-08 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198585, Requested 2033. Please try again in 4m26.976s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-09 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198574, Requested 1793. Please try again in 2m38.544s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-10 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198565, Requested 2033. Please try again in 4m18.336s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-11 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198555, Requested 2085. Please try again in 4m36.48s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- a-12 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198546, Requested 1884. Please try again in 3m5.76s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- r-01 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198535, Requested 2187. Please try again in 5m11.904s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- r-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198524, Requested 2029. Please try again in 3m58.896s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- r-03 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198515, Requested 2194. Please try again in 5m6.288s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- r-04 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198505, Requested 2101. Please try again in 4m21.792s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- amb-01 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198496, Requested 1789. Please try again in 2m3.12s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- amb-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198486, Requested 1963. Please try again in 3m13.968s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- m-01 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198476, Requested 2161. Please try again in 4m35.183999999s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
- m-02 (prompt_defect): Agent run failed: Groq request failed after 3 attempts. Groq API error: Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_01m13yrvvye92amjvwv8a42tvw` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198467, Requested 1882. Please try again in 2m30.768s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}
