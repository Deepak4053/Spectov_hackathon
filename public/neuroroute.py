"""Local inference, routing, and benchmarking for CPython and Pyodide."""
import ast
from collections import Counter
from json import loads
from math import ceil, fmod, isfinite, log, pow, sqrt
from operator import add, mul, sub, truediv
from pathlib import Path
import re
from time import perf_counter

DATA = loads(Path(__file__).with_name("inference-data.json").read_text(encoding="utf-8"))
COMPONENTS = DATA["components"]
KNOWLEDGE = {item["id"]: item for item in DATA["knowledge"]}
QUICK_FACTS = [
    ([re.compile(pattern, re.I) for pattern in item["aliases"]], item["answer"])
    for item in DATA["quick_facts"]
]
STOP = set("a an are as at be by can could do does for from get have how i if in is it me my of on or our should that the their to was we what when where which who why will with would you your please northstar tell long many much rule policy".split())
POLICIES = re.compile(r"\b(northstar|refund|retention|audit logs?|residency|prorat\w*|api (?:key|credential)|workspace|priority support|enterprise support|sso|saml|notification digest|deleted project|guest permissions?)\b", re.I)
HIGH_STAKES = re.compile(r"\b(dose|dosage|chest pain|medical|medication|symptoms|prescribe|diagnos\w*|lawsuit|legal advice|guaranteed return|invest my|my savings|dangerous|emergency)\b", re.I)
MATH_LANGUAGE = re.compile(r"\b(calculate|compute|evaluate|solve|plus|minus|percent|multiplied|divided)\b", re.I)
PERCENTAGE = re.compile(r"(\d*\.?\d+)\s*(?:%|percent)\s+of\s+\$?(\d*\.?\d+)", re.I)
OPERATORS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv, ast.Mod: fmod, ast.Pow: pow}
MS = 1000


def terms(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    suffixes = {"ies": "y", "s": ""}
    return [
        re.sub(r"ies$|s$", lambda match: suffixes[match[0]], word) if len(word) > 3 else word
        for word in tokens if word not in STOP
    ]


def search_index(documents):
    indexed = [(doc, Counter(terms(doc["topic"] + " " + doc["title"]))) for doc in documents]
    frequencies = Counter(word for _, counts in indexed for word in counts)
    average = sum(counts.total() for _, counts in indexed) / len(indexed)
    return indexed, frequencies, average


INDICES = (
    search_index([doc for doc in KNOWLEDGE.values() if not doc.get("deep")]),
    search_index(KNOWLEDGE.values()),
)


def answer(kind, confidence, text="", **details):
    return {"kind": kind, "confidence": confidence, "text": text, "sources": [], **details}


def retrieve(prompt, full=False):
    query = dict.fromkeys(terms(prompt))
    indexed, frequencies, average = INDICES[full]
    ranks = []
    for doc, counts in indexed:
        words = [word for word in query if word in counts]
        normalizer = 1.2 * (0.25 + 0.75 * counts.total() / average)
        score = sum(
            log(1 + (len(indexed) - frequencies[word] + 0.5) / (frequencies[word] + 0.5))
            * counts[word] * 2.2 / (counts[word] + normalizer)
            for word in words
        )
        if words:
            ranks.append((score, len(words), doc))
    ranks.sort(key=lambda row: row[0], reverse=True)
    if not ranks or ranks[0][1] < 2:
        return answer("unknown", 0.28)

    score, hits, doc = ranks[0]
    doc_id = doc["id"]
    if doc_id.startswith("billing-") and re.search("refund", prompt, re.I) and not re.search(r"\b(annual|yearly|monthly)\b", prompt, re.I):
        return answer(
            "clarify", 0.76,
            "Is this for an annual plan or a monthly subscription? Northstar has different refund policies for each.",
            choices=["Annual plan", "Monthly subscription"],
        )
    recognizable = len(query.keys() & INDICES[1][1].keys())
    if hits / recognizable < 0.55:
        return answer("unknown", 0.37)
    margin = (score - ranks[1][0]) / score if len(ranks) > 1 else 1
    if hits == 2 and margin < 0.2:
        return answer("unknown", 0.39)

    asked_channel = doc_id == "billing-annual" and re.search(r"\b(where|submit|request a refund)\b", prompt, re.I)
    asked_link = doc_id == "workspace-export" and re.search(r"\b(link|expire)\b", prompt, re.I)
    facts = doc["facts"] if asked_channel or asked_link else doc["facts"][:1]
    return answer(
        "grounded", min(0.97, 0.72 + hits * 0.042 + margin * 0.06),
        " ".join(fact["text"] for fact in facts),
        sources=[{key: doc[key] for key in ("id", "title", "section")}],
        factKeys=[fact["key"] for fact in facts],
    )


def arithmetic_input(prompt):
    normalized = prompt.translate(str.maketrans("×÷−", "*/-"))
    aliases = {"multiplied by": "*", "divided by": "/", "plus": "+", "minus": "-"}
    normalized = re.sub(r"\b(multiplied by|divided by|plus|minus)\b", lambda match: aliases[match[0].lower()], normalized, flags=re.I)
    normalized = re.sub(r"(\d)\s+x\s+(?=\d)", r"\1 * ", normalized, flags=re.I)
    normalized = re.sub(r"\b\d{1,3}(?:,\d{3})+(?!\d)", lambda match: match[0].replace(",", ""), normalized)
    if match := PERCENTAGE.search(normalized):
        return f"({match[1]} / 100) * {match[2]}"
    for part in re.findall(r"[\d.()+*/%\s^-]{3,}", normalized):
        expr = part.strip().removesuffix(".")
        if re.match(r"[\d.(+-]", expr) and re.search(r"\d\s*[+*/%^-]\s*[+\-.(\d]", expr) and re.search(r"[\d)]$", expr):
            return expr
    return None


def numeric_value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](numeric_value(node.left), numeric_value(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        return sign * numeric_value(node.operand)
    raise ValueError("Expected a number or arithmetic operator")


def calculate(expression):
    if not expression or len(expression) > 120 or not re.fullmatch(r"[0-9.()+*/%\s^-]+", expression):
        return None
    if "**" in expression or "//" in expression:
        return None
    try:
        # Python's parser enforces precedence. Only numeric AST nodes are evaluated.
        normalized = re.sub(r"\d+\.?\d*|\.\d+",
                            lambda number: (number[0].lstrip("0") or "0") if "." not in number[0] else number[0],
                            expression)
        result = numeric_value(ast.parse("(" + normalized.replace("^", "**") + ")", mode="eval").body)
        if isfinite(result) and abs(result) < 1e15:
            return float(format(result, ".12g"))
    except (SyntaxError, ValueError, ArithmeticError):
        pass
    return None


def estimate(prompt, attachment):
    expression = arithmetic_input(prompt)
    risk, policy, media = bool(HIGH_STAKES.search(prompt)), bool(POLICIES.search(prompt)), bool(attachment)
    math = not media and bool(expression or MATH_LANGUAGE.search(prompt))
    signals = []
    if risk:
        signals.append("High-stakes wording")
    if policy:
        signals.append("Handbook terms")
    if math:
        signals.append("Numerical expression")
    if media:
        signals.append("Image attachment" if attachment["type"] == "image" else "Audio attachment")

    if risk:
        route = "Cautious review"
    elif media:
        route = "Multimodal"
    elif policy and math:
        route = "Hybrid"
    elif policy:
        route = "Grounded RAG"
    elif math:
        route = "Tool-assisted"
    else:
        route = "Direct"
    return {
        "route": route, "signals": signals or ["General text request"],
        "risk": risk, "policy": policy, "math": math, "media": media, "expression": expression,
        "complexity": "High" if risk else "Moderate" if media or policy or math else "Low",
    }


def analyze_media(attachment):
    if not attachment:
        return None
    if attachment["type"] == "image" and (rgb := attachment.get("rgb")):
        groups = dict.fromkeys(("red", "green", "blue", "neutral"), 0)
        for red, green, blue in rgb:
            top = max(red, green, blue)
            color = "neutral" if top - min(red, green, blue) < 38 else "red" if top == red else "green" if top == green else "blue"
            groups[color] += 1
        color = max(groups, key=groups.get)
        share = groups[color] / len(rgb)
        return answer(
            "media", 0.98 if share >= 0.65 else 0.85,
            f"The image is {attachment['width']} × {attachment['height']} pixels. "
            f"Its dominant color group is {color} ({share:.0%} of sampled pixels).",
            color=color,
        )
    if attachment["type"] == "audio" and (samples := attachment.get("samples")) and len(samples) > 3:
        rate = attachment["sampleRate"]
        if rate > 0:
            energy = sum(sample * sample for sample in samples)
            crossings = sum(left <= 0 < right for left, right in zip(samples, samples[1:]))
            duration = attachment.get("duration") or len(samples) / rate
            frequency = round(crossings * rate / (len(samples) - 1))
            tone = ("The analyzed audio is effectively silent." if sqrt(energy / len(samples)) < 0.0001
                    else f"The measured zero-crossing rate is about {frequency} Hz.")
            return answer("media", 0.98, f"The audio is {duration:.2f} seconds long at {rate:,} Hz. {tone}", frequency=frequency)
    return answer("unknown", 0.2)


def compose(prompt, plan, evidence):
    if plan["risk"]:
        return answer(
            "risk", 0.32,
            "This is a high-stakes question. Ask a qualified professional who can review your situation. "
            "If you're facing immediate danger, contact local emergency services.",
        )
    if plan["media"]:
        return evidence.get("media") or answer("unknown", 0.2)
    retrieved, calculation = evidence.get("retrieval"), evidence.get("calculate")
    expr = plan["expression"]
    if plan["math"] and calculation is not None:
        amount = format(calculation, ".12g")
        if not plan["policy"]:
            return answer("calculation", 0.99, f"{expr} = {amount}", value=calculation, expression=expr)
        if retrieved and retrieved["kind"] == "grounded":
            return {
                **retrieved, "kind": "hybrid", "value": calculation, "expression": expr,
                "text": f"{retrieved['text']} The calculation {expr} equals {amount}.",
            }
    if plan["policy"]:
        return retrieved or answer("unknown", 0.25)
    if not plan["math"]:
        for patterns, text in QUICK_FACTS:
            if any(pattern.search(prompt) for pattern in patterns):
                return answer("fact", 0.96, text)
    return answer("unknown", 0.24)


def verify(plan, draft):
    if plan["risk"]:
        return "safe", "High-stakes gate confirmed an advisory-only response."
    kind = draft["kind"]
    if kind == "clarify":
        return "clarify", "Two plans have materially different policy terms."
    if kind in ("grounded", "hybrid"):
        source = KNOWLEDGE.get(draft["sources"][0]["id"]) if draft["sources"] else None
        facts = {fact["key"]: fact["text"] for fact in source["facts"]} if source else {}
        if not draft["factKeys"] or not all(facts.get(key) and facts[key] in draft["text"] for key in draft["factKeys"]):
            return "abstain", "The draft could not be matched to its cited source."
        if kind == "hybrid" and calculate(plan["expression"]) != draft["value"]:
            return "abstain", "The numerical result failed validation."
        return "accept", "Every policy claim matched its cited handbook entry."
    if kind == "calculation":
        if calculate(plan["expression"]) == draft["value"]:
            return "accept", "The arithmetic result was reproduced."
        return "abstain", "The arithmetic result failed validation."
    if kind in ("media", "fact"):
        return "accept", "No conflicting evidence was found."
    return "escalate", "The current index lacks sufficient evidence." if plan["policy"] else "The local responder lacks sufficient evidence."


class Run:
    def __init__(self, mode, budget, deadline, history, update):
        self.started = perf_counter()
        self.history = history
        self.update = update
        self.state = {
            "mode": mode, "budget": budget, "deadlineMs": deadline, "units": 0, "calls": 0, "tokens": None,
            "nodes": [], "edges": [], "events": [], "escalated": False,
        }

    def elapsed(self):
        return (perf_counter() - self.started) * MS

    def publish(self):
        if self.update:
            self.update({
                **self.state,
                "nodes": [node.copy() for node in self.state["nodes"]],
                "edges": list(self.state["edges"]),
                "events": list(self.state["events"]),
            })

    def queue(self, component, parents=(), phase=""):
        node = {
            "id": f"{component}-{len(self.state['nodes']) + 1}", "component": component,
            "label": COMPONENTS[component]["name"], "status": "queued", "phase": phase,
        }
        self.state["nodes"].append(node)
        self.state["edges"].extend({"from": parent["id"], "to": node["id"]} for parent in parents)
        self.publish()
        return node

    def start(self, node, reserve):
        component = node["component"]
        units = COMPONENTS[component]["units"]
        expected = 2200 if component == "gemini" else 0
        if self.history is not None:
            expected = self.history.get(component, 1 if component != "gemini" else 2200)
        budget_hit = self.state["units"] + units + reserve > self.state["budget"]
        if budget_hit or self.elapsed() + expected >= self.state["deadlineMs"]:
            node["status"] = "skipped"
            node["note"] = "Compute budget reserved or exhausted." if budget_hit else "Time budget exhausted."
            self.publish()
            return False
        self.state["units"] += units
        node["status"] = "running"
        self.publish()
        return True

    def complete(self, node, started, failed=False):
        node["status"] = "failed" if failed else "done"
        node["ms"] = (perf_counter() - started) * MS
        if not failed and self.history is not None:
            component = node["component"]
            prior = self.history.get(component, node["ms"])
            self.history[component] = prior * 0.75 + node["ms"] * 0.25
        self.publish()

    def step(self, node, work, reserve=0):
        if not self.start(node, reserve):
            return None
        started = perf_counter()
        try:
            result = work()
        except Exception:
            node["note"] = "Component execution failed."
            self.complete(node, started, failed=True)
            return None
        self.complete(node, started)
        return result

    def check(self, node, plan, draft):
        review = self.step(node, lambda: verify(plan, draft))
        if review:
            node["note"] = review[1]
            return review[0]
        return None

    def finish(self, result, status, confidence):
        return {
            **self.state, "answer": result, "status": status, "confidence": confidence, "ms": self.elapsed(),
            "plannedUnits": sum(COMPONENTS[node["component"]]["units"] for node in self.state["nodes"]),
        }


async def run_inference(prompt, attachment=None, mode="adaptive", budget=22, deadlineMs=8000,
                        threshold=0.87, provider=None, update=None, history=None):
    if not isinstance(prompt, str) or not (prompt.strip() or attachment):
        raise ValueError("Enter a prompt or attach a file to run inference.")
    prompt = prompt.strip()[:3000]
    run = Run(mode, budget, deadlineMs, history, update)
    estimator = run.queue("estimate")
    plan = run.step(estimator, lambda: estimate(prompt, attachment))
    if not plan:
        return run.finish(answer("unknown", 0, "The current budget is too small to start inference."), "Budget stop", 0)
    run.state["plan"] = plan

    fixed = mode == "fixed"
    review_required = fixed or plan["risk"] or plan["policy"]
    review_units = COMPONENTS["verify"]["units"] if review_required else 0
    reserve = COMPONENTS["respond"]["units"] + review_units
    tools = []
    if fixed or (plan["policy"] and not plan["risk"]):
        tools.append(("retrieval", lambda: retrieve(prompt, fixed)))
    if fixed or (plan["math"] and not plan["risk"]):
        tools.append(("calculate", lambda: calculate(plan["expression"])))
    if fixed or (plan["media"] and not plan["risk"]):
        tools.append(("media", lambda: analyze_media(attachment)))

    stages = [run.queue(component, [estimator]) for component, _ in tools]
    responder = run.queue("respond", stages or [estimator])
    checker = run.queue("verify", [responder]) if review_required else None
    evidence = {node["component"]: run.step(node, work, reserve) for node, (_, work) in zip(stages, tools)}
    draft = run.step(responder, lambda: compose(prompt, plan, evidence), review_units)
    if not draft:
        message = "The run reached its compute or time budget before drafting an answer."
        return run.finish(answer("unknown", 0, message), "Budget stop", 0)
    confidence = draft["confidence"]
    if not review_required and confidence >= threshold:
        return run.finish(draft, "Accepted", confidence)

    checker = checker or run.queue("verify", [responder], "fallback")
    action = run.check(checker, plan, draft)
    if action == "safe":
        run.state["escalated"] = not fixed
        run.state["events"].append("High-stakes review triggered.")
        return run.finish(draft, "Safe stop", 0.99)
    if action == "clarify":
        return run.finish(draft, "Needs clarification", confidence)
    if action == "accept":
        return run.finish(draft, "Verified", min(0.995, confidence + 0.03))
    if action is None:
        message = "The budget ended before verification could complete. Increase the budget to retry."
        return run.finish(answer("unknown", confidence, message), "Budget stop", confidence)

    if not fixed and plan["policy"] and action == "escalate":
        run.state["escalated"] = True
        run.state["events"].append("Low evidence triggered a search of the full handbook.")
        expanded = run.queue("deep", [checker], "escalation")
        found = run.step(expanded, lambda: retrieve(prompt, True), reserve)
        if found:
            expanded["note"] = (f"Evidence found in {found['sources'][0]['title']}." if found["sources"]
                                else "Expanded search returned insufficient evidence.")
            if found["kind"] == "clarify":
                return run.finish(found, "Needs clarification", found["confidence"])
            if found["kind"] == "grounded":
                evidence["retrieval"] = found
                revised = run.queue("respond", [expanded], "escalation")
                new_draft = run.step(revised, lambda: compose(prompt, plan, evidence), review_units)
                checker = run.queue("verify", [revised], "escalation")
                if new_draft and run.check(checker, plan, new_draft) == "accept":
                    return run.finish(new_draft, "Verified", min(0.995, new_draft["confidence"] + 0.03))

    if provider and not fixed and not (plan["policy"] or plan["media"] or plan["math"]) and action == "escalate":
        run.state["escalated"] = True
        run.state["events"].append("Low local confidence triggered one optional Gemini call.")
        external = run.queue("gemini", [checker], "escalation")
        if run.start(external, 0):
            started = perf_counter()
            run.state["calls"] += 1
            try:
                result = await provider(prompt, max(1, deadlineMs - run.elapsed()))
            except Exception:
                external["note"] = "Provider failed or timed out. Local fallback applied."
                run.complete(external, started, failed=True)
            else:
                run.complete(external, started)
                if result and result.get("text") and run.elapsed() < deadlineMs:
                    run.state["tokens"] = result.get("tokens")
                    return run.finish(answer("external", 0.55, result["text"]), "External draft", 0.55)

    if any(node["status"] == "skipped" for node in run.state["nodes"]):
        status, message = "Budget stop", "The run reached its budget before an evidence-backed answer was available."
    else:
        status = "Abstained"
        messages = {
            "math": "I couldn't evaluate that expression. Try a complete calculation such as (18 + 6) / 4.",
            "policy": "I couldn't find enough evidence in the Northstar handbook to answer. Try naming the exact policy or plan.",
            "media": "The attachment could not be analyzed. Try a supported image or audio format.",
        }
        message = next((text for kind, text in messages.items() if plan[kind]),
                       "The local demo doesn't have enough evidence for this question. Try a Northstar policy, a calculation, or a media attachment.")
    return run.finish(answer("unknown", confidence, message), status, confidence)


def percentile(values, fraction):
    return sorted(values)[max(0, ceil(len(values) * fraction) - 1)]


def summary(rows, mode):
    entries = [row[mode] for row in rows]
    times = [entry["ms"] for entry in entries]
    return {
        "passed": sum(entry["passed"] for entry in entries), "total": len(entries),
        "units": sum(entry["units"] for entry in entries) / len(entries),
        "p50": percentile(times, 0.5), "p95": percentile(times, 0.95),
        "calls": sum(entry["calls"] for entry in entries),
    }


async def benchmark(attachments, repeats=21, progress=None):
    rows = []
    modes = ("adaptive", "fixed")
    for mode in modes:
        await run_inference(DATA["cases"][0]["prompt"], mode=mode, budget=40, deadlineMs=10000)
    for index, case in enumerate(DATA["cases"]):
        media = attachments.get(case["media"])
        if case["media"] and not media:
            raise ValueError(f"Benchmark fixture missing: {case['media']}")
        row = {key: case[key] for key in ("name", "group", "prompt")}
        samples = {mode: [] for mode in modes}
        pattern = re.compile(case["pattern"], re.I if case["ignore_case"] else 0)
        for repeat in range(repeats):
            for mode in (modes if (repeat + index) % 2 == 0 else reversed(modes)):
                result = await run_inference(case["prompt"], attachment=media, mode=mode, budget=40, deadlineMs=10000)
                samples[mode].append(result["ms"])
                if repeat == 0:
                    actual = result["answer"]
                    sources = {source["id"] for source in actual["sources"]}
                    row[mode] = {
                        "passed": bool(pattern.search(actual["text"]))
                        and (not case["source"] or case["source"] in sources)
                        and (not case["status"] or result["status"] == case["status"]),
                        "units": result["units"], "calls": result["calls"], "status": result["status"],
                        "answer": actual["text"], "route": result.get("plan", {}).get("route"), "escalated": result["escalated"],
                    }
        for mode in modes:
            row[mode]["ms"] = percentile(samples[mode], 0.5)
        rows.append(row)
        if progress:
            progress(len(rows), len(DATA["cases"]))
    adaptive, fixed = (summary(rows, mode) for mode in modes)
    return {
        "rows": rows, "adaptive": adaptive, "fixed": fixed, "repeats": repeats,
        "computeSaved": (1 - adaptive["units"] / fixed["units"]) * 100,
        "latencySaved": (1 - adaptive["p50"] / fixed["p50"]) * 100 if fixed["p50"] else 0,
    }
