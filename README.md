# Marico AI Telecalling Agent

## Layout
- `agent/data.py`: loads `Marico_Synthetic_Data.xlsx` into SQLite (`marico.db`) and adds the `orders` and `call_events` tables.
- `agent/tools.py`: the deterministic business tools the LLM calls. They handle identity, recommendations, product search, cart, read-back, confirmation, callbacks, complaints, escalation, discounts, do-not-call and market insights.
- `agent/scheduler.py`: the "when to call" logic, a ranked daily call list.
- `agent/prompts.py`: the system prompt.
- `agent/llm_agent.py`: Gemini function-calling agent wired to the tools.
- `agent/chat.py`: interactive text call in the terminal.
- `tests/`: tool unit tests mapped to `Call_Scenarios` IDs, plus offline agent-loop tests.

## Run
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # then put your GEMINI_API_KEY in it
.venv/bin/python -m agent.data          # build marico.db from the Excel (also auto-built on first use)
.venv/bin/python -m agent.scheduler     # today's call list
.venv/bin/python -m agent.chat R002     # text call: you play the retailer (/cart, /events, /quit)
.venv/bin/python -m pytest -q           # tests (no API key needed)
```

## Guarantees enforced in code (not in the prompt)
- Do-not-call retailers can't be called. Purchase history isn't shared until identity is confirmed.
- Quantities are set, not added. A change midway replaces the old value.
- An order can't exceed the mapped distributor's stock. Out-of-stock SKUs return in-stock alternatives.
- Boxes, cartons and peti are never converted. The agent must ask for pieces.
- Litres and kg convert only when they divide evenly into the pack size, so 10 L of Saffola Gold 1 L = 10 units.
- An order is created only after a read-back of the *latest* cart and an explicit yes.
- Order value uses `Distributor_Billing_Price_INR`. Discounts are never authorised, only logged.
