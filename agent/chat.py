"""Interactive text call: `python -m agent.chat R002`.

You play the retailer. Tool calls and the cart are printed so you can see what
the deterministic layer decided. Commands: /cart, /events, /quit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .llm_agent import DEFAULT_MODEL, SalesAgent
from .tools import SalesTools

DIM, BOLD, GREEN, RED, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[31m", "\033[0m"
CART_TOOLS = {"set_item_quantity", "confirm_order"}


def _short(d: dict, limit=300) -> str:
    s = json.dumps(d, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…"


def print_cart(tools: SalesTools):
    cart = tools.view_cart()
    if not cart["lines"]:
        print(f"{DIM}   cart: (empty){RESET}")
        return
    for l in cart["lines"]:
        print(f"{DIM}   cart: {l['product']} {l['pack_size']} x{l['quantity_units']} = ₹{l['line_value_inr']}{RESET}")
    print(f"{DIM}   cart total: ₹{cart['total_value_inr']}{RESET}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("retailer_id", help="Retailer_ID (R002) or Synthetic_Contact_ID (TEST-0002)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()

    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        print(f"{RED}GEMINI_API_KEY not set. Put it in marico_agent/.env{RESET}")
        sys.exit(1)

    tools = SalesTools()
    start = tools.start_call(a.retailer_id)
    if not start["ok"]:
        print(f"{RED}Cannot call {a.retailer_id}: {start['error']}. {start.get('agent_instruction', '')}{RESET}")
        sys.exit(1)
    print(f"{BOLD}Calling {start['retailer_name']}, {start['city']} "
          f"({start['preferred_language']}, window {start['calling_window']}) — call {tools.s.call_id}{RESET}")

    def on_tool(name, args, result):
        mark = GREEN + "ok" if result.get("ok") else RED + result.get("error", "fail")
        print(f"{DIM}   ⚙ {name}({_short(args, 120)}) → {mark}{RESET}{DIM} {_short(result)}{RESET}")
        if name in CART_TOOLS:
            print_cart(tools)

    agent = SalesAgent(tools, model=a.model, on_tool=on_tool)
    print(f"{BOLD}Agent:{RESET} {agent.open()}")
    while not agent.ended:
        try:
            text = input(f"{BOLD}Retailer:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/cart":
            print_cart(tools)
            continue
        if text == "/events":
            for e in tools.s.events:
                print(f"{DIM}   {e}{RESET}")
            continue
        print(f"{BOLD}Agent:{RESET} {agent.send(text)}")

    if not agent.ended:
        tools.close_call("no_order")
    print(f"\n{BOLD}Outcome:{RESET} {tools.s.outcome}  order: {tools.s.order_id or '-'}")
    if tools.s.order_id:
        print(f"{DIM}orders/{tools.s.order_id}.json written{RESET}")


if __name__ == "__main__":
    main()
