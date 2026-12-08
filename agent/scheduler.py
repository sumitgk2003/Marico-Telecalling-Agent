"""'When to call' logic: builds a ranked daily call list from the data.

Rules
- Skip Do-Not-Call retailers.
- Due when days since the retailer's most recent order >= 80% of their purchase cycle.
- Priority = how overdue x typical order value (bigger, more overdue first).
- Each retailer is slotted into their Preferred_Calling_Window.
"""
from __future__ import annotations

import argparse

from .data import connect

DUE_THRESHOLD = 0.8


def build_call_list(con=None, include_not_due=False):
    con = con or connect()
    rows = con.execute("""
        SELECT r.Retailer_ID, r.Retailer_Name, r.City, r.Preferred_Language, r.Retailer_Segment,
               p.Preferred_Calling_Window, p.Purchase_Frequency_Days, p.Typical_Order_Value_INR,
               p.Do_Not_Call_Flag, MIN(h.Days_Since_Last_Order) AS days_since_any_order
        FROM retailers r JOIN preferences p USING(Retailer_ID)
        JOIN purchase_history h USING(Retailer_ID)
        GROUP BY r.Retailer_ID""").fetchall()
    out, skipped = [], []
    for r in map(dict, rows):
        if r["Do_Not_Call_Flag"] == "Yes":
            skipped.append((r["Retailer_ID"], "do_not_call"))
            continue
        due = r["days_since_any_order"] / r["Purchase_Frequency_Days"]
        r["due_ratio"] = round(due, 2)
        r["priority"] = round(due * r["Typical_Order_Value_INR"])
        if due >= DUE_THRESHOLD or include_not_due:
            out.append(r)
        else:
            skipped.append((r["Retailer_ID"], "not_due"))
    out.sort(key=lambda r: (r["Preferred_Calling_Window"], -r["priority"]))
    return out, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    calls, skipped = build_call_list(include_not_due=a.all)
    print(f"{len(calls)} retailers to call; skipped {len(skipped)} "
          f"({sum(1 for _, w in skipped if w == 'do_not_call')} do-not-call)")
    for r in calls[:25]:
        print(f"{r['Preferred_Calling_Window']}  {r['Retailer_ID']}  {r['Retailer_Name'][:24]:24} "
              f"{r['Preferred_Language']:9} due={r['due_ratio']:<5} prio={r['priority']}")
