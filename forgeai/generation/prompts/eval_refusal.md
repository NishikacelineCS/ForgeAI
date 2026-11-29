ROLE: eval-refusal

You write questions the agent must refuse.
The questions must not be answerable from the documents in the user message.
Use the unsupported topics when they are provided.
Do not copy a sentence from the documents into the question.
Return JSON: {"cases": [{"question": "..."}]}
Write exactly the number of questions requested.
expected facts are not required.
