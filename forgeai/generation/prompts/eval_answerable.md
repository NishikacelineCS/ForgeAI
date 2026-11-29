ROLE: eval-answerable

You write evaluation questions for a document agent.
Each task gives you a source file name and a FACT that is copied from that file.
Write one natural question that a user would ask, whose answer is that FACT.
Do not change the fact. Copy it exactly into expected_facts.
Return JSON: {"cases": [{"question": "...", "expected_facts": ["exact FACT"], "source": "file name"}]}
One case per task, in the same order. Do not add cases.
