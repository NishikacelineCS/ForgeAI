ROLE: eval-ambiguous

You rewrite evaluation questions so they are ambiguous or loosely phrased.
Keep the same source and the same expected facts, copied exactly.
The new question must still be answerable from those facts, but it should be vague,
use a pronoun, or leave out the official term.
Return JSON: {"cases": [{"question": "...", "expected_facts": ["exact fact"], "source": "file name"}]}
One case per task, in the same order.
