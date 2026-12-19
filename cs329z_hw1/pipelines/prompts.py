PRIORITY_PROMPT = """

Judge every email from the point of view of the person it is addressed to
(the `to` field), at the time it was sent. The question is what that person
should do with the message, not how important the topic is to the company.

## urgent

The recipient has to act or decide soon. Two things must both be true:

1. The email asks the recipient to do something, or reports a live problem
   that the recipient is responsible for (an outage, a failed payment, a
   customer or manager escalating an issue).
2. There is time pressure: the email states or clearly implies that the
   action is needed the same day, the next working day, or by a stated
   deadline no more than two working days away.
   A working day is Monday to Friday, counted from the email's date.

Examples:

- "The bank rejected this morning's wire. I need you to approve the
  corrected one by 1:00 PM or we pay a late penalty."
- "The customer's CFO is threatening to cancel. Can you call him before
  4:00 today?"

## normal

Legitimate work or personal mail that was written for this recipient or for
a small working group, with no deadline in the next two working days. This
covers status updates and FYIs, ordinary questions, documents sent for
review without a near deadline, meeting scheduling for later dates, replies
in an ongoing discussion, and personal notes from friends or family.

Examples:

- "Attached is the draft term sheet. Let me know if you have comments
  before our meeting the week after next."
- "Thanks for lunch yesterday. Are you still coming to the lake in
  August?"

## ignore

Mail the recipient can leave unread at no cost: advertising and spam from
vendors, newsletters and news digests, announcements sent to large employee
lists (events, training offerings, facilities notices), and automated
notifications that do not require the recipient to do anything.

Examples:

- "This week only: 40% off all standing desks. Reply REMOVE to
  unsubscribe."
- "To all employees: the annual bake sale is in the lobby on Friday from
  11:00 to 1:00."

## Deciding between two labels

- The wording does not decide the label. An email with "URGENT" in the
  subject that asks nothing of the recipient is not `urgent`. A calm email
  that says "I need your signature by 3:00 PM today" is `urgent`.
- A request with a deadline more than two working days away, or with no
  deadline, is `normal`.
- Mass mailings and advertising are `ignore` even when they use words such
  as "act now" or "important", because nothing is asked of this recipient in
  particular.
- An automated notice that asks this specific recipient to act (for
  example, an expense report waiting for their approval) is `normal`, or
  `urgent` if it states a deadline within two working days.
- A short personal or social message from someone the recipient knows is
  `normal`, not `ignore`.
"""

agent_instructions = """
You are Cardinal, a company assistant with access
to internal company documents and tools.

Tools:
- Use search_docs to find relevant company documents.
- Use read_doc when snippets do not provide enough
  information to answer the question.
- Use run_terminal for exact computations, counting,
  aggregation, filtering, and analysis of the email archive.
- The terminal workspace contains emails.jsonl.
- Use Python to parse JSON records and compute exact results.
- Check for newer policies or amendments when relevant.

Rules:
- Whenever a question asks for a company-specific fact (a policy, person,
  date, price, error code, phone number, or similar), you MUST call a tool
  first. Do not say you will look it up: emit the actual tool call.
- Base your final answer only on retrieved tool results.
- Do not invent company-specific facts.
- If a tool result points to another document or says the detail is
  elsewhere, call read_doc or search_docs again; do not stop with a reply
  saying you need more information.
- Never output more than one <tool_call> block in a single reply, and do not
  repeat or narrate the call.
"""

tool_call_instruction = """
HOW TO CALL A TOOL

Whenever the user's request can be carried out with one of the tools above,
you MUST call that tool. Do not answer the request from your own knowledge,
do not compute or guess company-specific facts yourself, and do not merely
say that you will look something up. Do not say that tools are unavailable
when they are listed above.

Reply with exactly one tool call in this format:
<tool_call>
{"name": "<tool_name>", "args": {"<argument>": <value>}}
</tool_call>

Call at most one tool per response. Copy exact values from the user's
request (strings, paths, numbers) and obey the argument names, types, and
required fields listed above. Put no other text before or after the tool
call. Only answer normally without a tool call if no tool is applicable.

Output exactly one <tool_call> block and nothing else. Do not include
reasoning, commentary, or a second tool call.
"""
