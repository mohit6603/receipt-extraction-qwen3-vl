"""Automatic checks of the receipt labels -> flags for a visual re-check. Labels are only read, never changed.

Usage (from the project folder):
    .venv/bin/python src/check_labels.py --split train --out metadata/label_recheck_flags.csv

Each flag names a receipt, a field, the check that fired, a severity (high, medium, low) and the details.
A flag is a hint, not a verdict: the receipt image decides. Spacing and punctuation are not checked.
- format:      dates, GST numbers, amounts, empty strings
- arithmetic:  quantity x unit price = amount; items + tax + service charge (+ rounding) = total
- rules:       no stock codes, "@ price" or unit codes in item descriptions (metadata/label_fix_summary.md)
- same shop:   company, address, GST number and item names spelled the same on every receipt of one shop
- readings:    where the zero-shot model (outputs/train_baseline) or the fine-tuned model on dev100
               (outputs/dev100_lora_v1_ep2, never trained on) reads a value differently
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from evaluate import match_items, norm_alnum, parse_date, to_decimal

ROOT = Path(__file__).resolve().parents[1]
CENT = Decimal("0.01")
ROUNDING = Decimal("0.02")  # Malaysian cash rounding to the nearest 0.05 changes a total by at most 0.02
RULE_RE = re.compile(r"^\d{4,}\s|@|\sEA$|\sPCS$")  # stock code first, "@ price", unit code last
SEVERITY = {"high": 0, "medium": 1, "low": 2}


def dec(v):
    return to_decimal(v) if v is not None else None


def gst_digits(v):
    """Digits only, so 'GST REG #000656195584' and '0006 5619 5584' compare equal to the plain number."""
    d = re.sub(r"\D", "", v) if v else ""
    return d or None


def text_close(a, b):
    """Same letters and digits apart from a small spelling difference (not just spacing or punctuation)."""
    x, y = norm_alnum(a or ""), norm_alnum(b or "")
    return x != y and fuzz.ratio(x, y) >= 85


def check_one(name, lab, flag):
    for k, v in lab.items():
        if v == "":
            flag(name, k, "empty_string", "high", "empty string instead of null or a value")

    if lab["date"] is None:
        flag(name, "date", "date_missing", "high", "no date")
    elif parse_date(lab["date"]) is None:
        flag(name, "date", "date_unreadable", "high", lab["date"])
    elif not 2015 <= parse_date(lab["date"]).year <= 2018:
        flag(name, "date", "date_year", "medium", f"{lab['date']} is in {parse_date(lab['date']).year}")

    tn = lab["tax_number"]
    if tn is not None and (re.search(r"[^\d\s]", tn) or not re.fullmatch(r"\d{12}", gst_digits(tn) or "")):
        flag(name, "tax_number", "gst_format", "high", f"{tn} is not 12 digits")

    total, tax, svc = dec(lab["total"]), dec(lab["tax_amount"]), dec(lab["service_charge"])
    for k, v in (("total", total), ("tax_amount", tax), ("service_charge", svc)):
        if lab[k] is not None and v is None:
            flag(name, k, "amount_unreadable", "high", lab[k])
    if total is None and lab["total"] is None:
        flag(name, "total", "total_missing", "high", "no total")
    elif total is not None and total <= 0:
        flag(name, "total", "total_not_positive", "high", lab["total"])
    if total and tax and tax > 0 and tax / total > Decimal("0.11"):
        flag(name, "tax_amount", "tax_too_large", "medium", f"tax {tax} is {100 * tax / total:.1f}% of total {total}")

    items = lab["line_items"] or []
    if lab["line_items"] is None:
        flag(name, "line_items", "items_missing", "medium", "line_items is null")
    item_sum = Decimal(0)
    for i, it in enumerate(items):
        where = f"line_items[{i}]"
        desc, q, u, a = it["description"], it["quantity"], dec(it["unit_price"]), dec(it["amount"])
        if not desc:
            flag(name, where, "item_no_description", "high", json.dumps(it, ensure_ascii=False))
        if a is None:
            flag(name, where, "item_amount_unreadable", "high", f"{desc}: amount {it['amount']}")
        else:
            item_sum += a
        if it["unit_price"] is not None and u is None:
            flag(name, where, "item_unit_price_unreadable", "high", f"{desc}: unit_price {it['unit_price']}")
        if q is not None and (isinstance(q, bool) or not isinstance(q, (int, float))):
            flag(name, where, "item_quantity_type", "high", f"{desc}: quantity {q!r}")
        elif q is not None and q <= 0:
            flag(name, where, "item_quantity_not_positive", "low", f"{desc}: quantity {q}")
        elif q is not None and u is not None and a is not None:
            qd = Decimal(str(q))
            expect = (qd * u).quantize(CENT, ROUND_HALF_UP)
            # a unit price printed rounded to 2 decimals can be off by half a cent per unit; some shops print
            # the unit price before 6% GST and the line amount after it
            tol = max(CENT, qd * Decimal("0.005") + CENT)
            if abs(expect - a) > tol and abs(expect * Decimal("1.06") - a) > tol * Decimal("1.06"):
                flag(name, where, "item_math", "high", f"{desc}: {q} x {it['unit_price']} = {expect}, amount is {it['amount']}")
        if desc and RULE_RE.search(desc):
            flag(name, where, "item_rule", "medium", f"code, @ price or unit code in description: {desc}")

    if items and total is not None:
        diff = total - item_sum
        explained = [Decimal(0), tax or 0, svc or 0, (tax or 0) + (svc or 0)]
        if not any(abs(diff - e) <= ROUNDING for e in explained):
            sev = "low" if diff < 0 else "medium"  # items above the total usually mean a printed discount row
            flag(name, "total", "items_vs_total", sev,
                 f"items add up to {item_sum}, total {total}, tax {lab['tax_amount']}, service {lab['service_charge']}: "
                 f"{diff:+} unexplained")
    return item_sum


def same_shop_agreement(labs, min_count=3):
    """Receipts whose company, address or GST number is written exactly like at least min_count receipts
    of the same shop (same GST number); a single model reading against that is most likely the model's misread."""
    by_gst = defaultdict(list)
    for n, lab in labs.items():
        if lab["tax_number"]:
            by_gst[gst_digits(lab["tax_number"])].append(n)
    agreed = {"company": set(), "address": set(), "tax_number": set()}
    for names in by_gst.values():
        if len(names) >= min_count:
            agreed["tax_number"].update(names)
        for field in ("company", "address"):
            counts = Counter(norm_alnum(labs[n][field] or "") for n in names)
            agreed[field].update(n for n in names if counts[norm_alnum(labs[n][field] or "")] >= min_count)
    return agreed


def check_same_shop(labs, flag):
    by_gst = defaultdict(list)
    for n, lab in labs.items():
        if lab["tax_number"]:
            by_gst[gst_digits(lab["tax_number"])].append(n)
    for g, names in by_gst.items():
        if len(names) < 2:
            continue
        for field in ("company", "address"):
            counts = Counter(norm_alnum(labs[n][field] or "") for n in names)
            top, top_n = counts.most_common(1)[0]
            raw_top = next(labs[n][field] for n in names if norm_alnum(labs[n][field] or "") == top)
            for n in names:
                v = labs[n][field]
                if top_n >= 2 and norm_alnum(v or "") != top and text_close(v, raw_top):
                    flag(n, field, "same_shop_spelling", "high",
                         f"'{v}' vs '{raw_top}' on {top_n} other receipts with GST {g}")
        descs = Counter(norm_alnum(it["description"]) for n in names for it in (labs[n]["line_items"] or [])
                        if it["description"])
        frequent = [d for d, c in descs.items() if c >= 2]
        for n in names:
            for i, it in enumerate(labs[n]["line_items"] or []):
                d = norm_alnum(it["description"] or "")
                if not d or descs[d] >= 2:
                    continue
                for f in frequent:
                    if (re.findall(r"\d+", d) == re.findall(r"\d+", f) and len(f) >= 6
                            and fuzz.ratio(d, f) >= 90):
                        flag(n, f"line_items[{i}]", "same_shop_item_spelling", "medium",
                             f"'{it['description']}' vs an item written '{f}' ({descs[f]}x) at the same shop")
                        break
    by_company = defaultdict(list)
    for n, lab in labs.items():
        by_company[norm_alnum(lab["company"] or "")].append(n)
    for names in by_company.values():
        gsts = Counter(gst_digits(labs[n]["tax_number"]) for n in names if labs[n]["tax_number"])
        if len(gsts) < 2:
            continue
        top, top_n = gsts.most_common(1)[0]
        for n in names:
            g = gst_digits(labs[n]["tax_number"])
            if g and g != top and top_n >= 2 and Levenshtein.distance(g, top) <= 2:
                flag(n, "tax_number", "same_shop_gst", "high",
                     f"{labs[n]['tax_number']} vs {top} on {top_n} other receipts of '{labs[n]['company']}'")


def check_readings(name, lab, item_sum, out, reader, strong, flag, agreed):
    """Compare one model reading with the label. Weak readers only flag the patterns that point at the label,
    and not where the label agrees with the same shop's other receipts (agreed: field -> set of receipts)."""
    sev = "high" if strong else "medium"
    for field in ("company", "address"):
        if strong and norm_alnum(lab[field] or "") != norm_alnum(out.get(field) or ""):
            flag(name, field, "reading_differs", sev, f"{reader}: '{out.get(field)}'")
        elif not strong and name not in agreed[field] and text_close(lab[field], out.get(field)):
            near = Levenshtein.distance(norm_alnum(lab[field]), norm_alnum(out.get(field))) <= 3
            flag(name, field, "reading_spelling", "medium" if near else "low", f"{reader}: '{out.get(field)}'")
    dl, do = parse_date(lab["date"] or ""), parse_date(out.get("date") or "")
    if dl and do and dl != do:
        flag(name, "date", "reading_differs", sev, f"{reader}: {out.get('date')}")
    gl, go = gst_digits(lab["tax_number"]), gst_digits(out.get("tax_number"))
    if gl and go and gl != go and (strong or name not in agreed["tax_number"]):
        close = Levenshtein.distance(gl, go) <= 2
        flag(name, "tax_number", "reading_differs", "high" if (strong or close) else "medium", f"{reader}: {out.get('tax_number')}")
    elif strong and (gl is None) != (go is None):
        flag(name, "tax_number", "reading_differs", sev, f"{reader}: {out.get('tax_number')}")
    for field in ("total", "tax_amount", "service_charge"):
        a, b = dec(lab[field]), dec(out.get(field))
        if a is not None and b is not None and a != b:
            if strong or (field == "total" and abs(a - b) > ROUNDING) or (field == "tax_amount" and a > 0 and b > 0 and abs(a - b) >= Decimal("0.05")):
                flag(name, field, "reading_differs", sev, f"{reader}: {out.get(field)}")
        elif strong and (a is None) != (b is None):
            flag(name, field, "reading_differs", sev, f"{reader}: {out.get(field)}")
    items = lab["line_items"] or []
    pred = out.get("line_items") if isinstance(out.get("line_items"), list) else []
    if strong:
        pairs = match_items(items, pred)
        bad = [li["description"] for li, _, ok in pairs if not ok]
        if bad or len(pred) != len(items):
            flag(name, "line_items", "reading_differs", sev,
                 f"{reader}: {len(pred)} items vs {len(items)} in label; not matching: {bad[:4]}")
    total = dec(lab["total"])
    if total is not None and items:
        gap = total - item_sum - (dec(lab["tax_amount"]) or 0) - (dec(lab["service_charge"]) or 0)
        label_amounts = Counter(dec(i["amount"]) for i in items)
        for it in pred:
            a = dec(it.get("amount"))
            if a is not None and a > 0 and label_amounts[a] == 0 and abs(gap - a) <= ROUNDING:
                flag(name, "line_items", "missing_item", "high",
                     f"items + tax are {gap:+} short of the total; {reader} reads an item '{it.get('description')}' {a}")
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--out", required=True, help="CSV of flags, e.g. metadata/label_recheck_flags.csv")
    args = ap.parse_args()

    label_dir = ROOT / args.split / "receipt_labeled_text"
    labs = {p.stem: json.loads(p.read_text()) for p in sorted(label_dir.glob("*.json"))}
    flags = []

    def flag(name, field, check, severity, detail):
        flags.append((name, field, check, severity, detail))

    agreed = same_shop_agreement(labs)
    readers = [("zero-shot model", "train_baseline", False), ("fine-tuned model (dev100)", "dev100_lora_v1_ep2", True)]
    for name, lab in labs.items():
        item_sum = check_one(name, lab, flag)
        for reader, run, strong in readers:
            p = ROOT / "outputs" / run / f"{name}.json"
            if p.exists():
                check_readings(name, lab, item_sum, json.loads(p.read_text()), reader, strong, flag, agreed)
    check_same_shop(labs, flag)

    flags.sort(key=lambda f: (SEVERITY[f[3]], int(re.sub(r"\D", "", f[0]) or 0), f[1]))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["receipt", "field", "check", "severity", "detail"])
        w.writerows(flags)

    by_sev = {s: {f[0] for f in flags if f[3] == s} for s in SEVERITY}
    print(f"{len(labs)} labels checked, {len(flags)} flags")
    for s in SEVERITY:
        print(f"  {s:6s} {sum(f[3] == s for f in flags):4d} flags on {len(by_sev[s]):3d} receipts")
    print("  receipts with a high or medium flag:", len(by_sev["high"] | by_sev["medium"]))
    for c, k in Counter((f[2], f[3]) for f in flags).most_common():
        print(f"    {c[0]:28s} {c[1]:6s} {k}")
    print("flags written to", out)


if __name__ == "__main__":
    main()
