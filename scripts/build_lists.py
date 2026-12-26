#!/usr/bin/env python3
"""Tool questions and checklists whose answers are mostly "no", for v4 (build_train.py record format).

usage: build_lists.py TOOLACE_JSON HERMES_DIR BROAD_SRC BROAD_DIR OUT_DIR --avoid FILE... [--tools 5000] [--checks 5000] [--seed 4]

TOOLACE_JSON: Team-ACE/ToolACE data.json (Apache-2.0), the only tool source trained on. HERMES_DIR: NousResearch/hermes-function-calling-v1
(Apache-2.0), used for the held-out test only. BROAD_SRC: the tasksource set build_broad.py reads; BROAD_DIR: its output (its items are not reused,
its held-out source families stay held out, and the held-out checklists are made from broad-heldout.jsonl).

Tool records: one yes/no question per tool, or one choose-one question over the tools. Unrelated tools from other records are added as extra
"no" answers. An added tool that resembles a called tool or the request is not used, because its "no" could be wrong.
Checklist records: a choose-one question turned into one yes/no question per option. About a third leave the right option out, so every answer is
"no"; some stack several short items, so several answers are "yes".
Writes lists.jsonl, lists-heldout.jsonl and lists-stats.json.
"""
import argparse, collections, glob, json, os, random, re, sys
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_broad import SKIP, family, grams, opener, texts

STOP = set("a an the of to for in on and or with by from is are be this that these those it its as at my me i you your we our can could please would will get gets retrieve retrieves fetch fetches find return returns "
           "provide provides given specific specified information data details api function tool list based using use user users about which what how need want like also any all some new name id string number value".split())
# questions about degrees, votes or word choice: a wrong option there is often nearly right
FUZZY = re.compile(r"HelpSteer|proto_qa|scruples|prosocial|discovery|circa|disrpt|TuringBench|websrc|silicone|wili|miam|patent-phrase|hate|offens|wiki_hop|goal-step", re.I)   # wiki_hop: its rows lack the documents needed to answer
GENERIC = re.compile(r"criteri|option|label|categor", re.I); ANSWERS = re.compile(r"answer", re.I)
NONE_FITS = re.compile(r"\bnone of|no (available |provided |suitable )?(function|tool)s?\b|not match any|unrelated|not related|not designed|cannot be used|can't be used", re.I)
LACKS = re.compile(r"\black|missing|need|requir|provide the|specify|could you|please provide|parameter|argument", re.I)
YES_NO = [{"yes": "Yes", "no": "No"}, {"yes": None, "no": None}]
TOOL_YES_NO = YES_NO + [{"yes": "Call this tool.", "no": "Do not call this tool."}, {"call": "The assistant should call it.", "skip": "The assistant should not call it."}]
WORD = re.compile(r"[a-z0-9]+")
flat = lambda s: " ".join(WORD.findall(str(s).lower()))
def tool_key(t): return flat(t.get("name") or t.get("api_name")), flat(t.get("description") or t.get("api_description") or "")[:80]


def tool_keys(o):
    """(name, start of the description) of every tool definition inside a test record, also those stored as JSON text."""
    if isinstance(o, dict):
        if (o.get("name") or o.get("api_name")) and len(o) > 1: yield tool_key(o)
        for v in o.values(): yield from tool_keys(v)
    elif isinstance(o, list):
        for v in o: yield from tool_keys(v)
    elif isinstance(o, str) and o.lstrip().startswith(("{", "[")):
        try: yield from tool_keys(json.loads(o))
        except ValueError: pass


def words(s):
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).lower()
    return {re.sub(r"(ing|ies|es|s|ed)$", "", w) for w in WORD.findall(s) if len(w) > 2 and w not in STOP}


def yesno(q, hit, forms):
    """(question, gold) for one yes/no question in one of the two shapes the model sees: a true/false field or a two-option choice."""
    if forms is None: return {"type": "noul", "instructions": q}, {"true": float(hit), "false": float(not hit)}
    keys = list(forms); return {"type": "choice", "instructions": q, "criteria": forms}, {keys[0]: float(hit), keys[1]: float(not hit)}


def slug(s, i, rng, style):
    if style == 0: return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_")[:48] or f"q{i}"
    return (f"q{i}", f"candidate_{i:02d}", f"item_{i + 1}")[style - 1]


# --- tools -----------------------------------------------------------------------------------------------------------------------------------

def toolace(path):
    """Decision points: (request turns, tools, names called before the next user turn, kind) with kind in called, in_steps (some calls
    wait for another tool's answer), none_fits, not_yet (a needed value is missing)."""
    for i, r in enumerate(json.load(open(path))):
        s = r["system"]; j = s.find("\n[")
        try: tools = json.JSONDecoder().raw_decode(s[j + 1:])[0]
        except ValueError: continue
        tools = [{k: t[k] for k in ("name", "description", "parameters") if t.get(k)} for t in tools if t.get("name")]
        names = [t["name"] for t in tools]; conv = r["conversations"]
        if not tools or len(set(names)) != len(names): continue
        users = [k for k, m in enumerate(conv) if m["from"] == "user"]
        k = users[-1] if len(users) > 1 and i % 2 else users[0]   # half of the longer dialogues are asked at their last request
        after = []
        for m in conv[k + 1:]:
            if m["from"] == "user": break
            if m["from"] == "assistant": after.append(m["value"])
        if not after: continue
        turns = [{"role": m["from"], "content": m["value"][:1500]} for m in conv[:k + 1]]; first = after[0]
        if first.startswith("["):
            hit = {n for a in after if a.startswith("[") for n in names if re.search(r"(^\[|[,)]\s*)" + re.escape(n) + r"\(", a)}
            now = {n for n in hit if n + "(" in first}
            if hit: yield f"toolace-{i}", turns, tools, hit, "called" if hit == now else "in_steps"
        elif NONE_FITS.search(first) and not re.search(r"\blacks? |missing", first): yield f"toolace-{i}", turns, tools, set(), "none_fits"
        elif LACKS.search(first): yield f"toolace-{i}", turns, tools, set(), "not_yet"


def hermes(d):
    """The same decision points from Hermes and Glaive, first request only."""
    for f in ("func-calling-singleturn", "glaive-function-calling-5k"):
        for r in json.load(open(f"{d}/{f}.json")):
            try: tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
            except (ValueError, TypeError): continue
            tools = [t.get("function", t) for t in tools or []]; tools = [{k: t[k] for k in ("name", "description", "parameters") if t.get(k)} for t in tools if t.get("name")]
            names = [t["name"] for t in tools]; conv = [m for m in r["conversations"] if m["from"] != "system"]
            if not tools or len(set(names)) != len(names) or len(conv) < 2 or conv[0]["from"] not in ("human", "user"): continue
            hit = set()
            for m in conv[1:]:
                if m["from"] in ("human", "user"): break
                if m["from"] == "gpt": hit |= set(re.findall(r"""<tool_call>\s*\{.*?["']name["']:\s*["']([^"']+)["']""", m["value"], re.S)) & set(names)
            if hit: yield f"{'hermes' if 'single' in f else 'glaive'}-{r['id']}", [{"role": "user", "content": conv[0]["value"][:3000]}], tools, hit, "called"


NOW = ["Should the assistant call `{n}` now, with what the user has given so far?", "Mark yes if `{n}` should be called as the next step for the latest request, no otherwise.",
       "Is the assistant able and right to call `{n}` at this point?"]
ANY = ["Should the assistant call `{n}` to handle the latest request?", "Is the tool `{n}` needed for this request?", "Does handling this request require `{n}`?",
       "Given the request and the tools, mark `{n}` yes if it should be used and no if it should not."]
PICK = ["Which tool should the assistant call for this request?", "Which tool does handling this request mainly require?", "Pick the tool that fits the request.", "Which of these tools should be used next?"]


def tool_record(item, pool, rng, src, max_chars=14000):
    rid, turns, tools, hit, kind = item; request = turns[-1]["content"]; want = words(request)
    called = [words(t["name"] + " " + t.get("description", "")) for t in tools if t["name"] in hit]
    def unrelated(t):
        w = words(t["name"] + " " + t.get("description", ""))
        return len(w) >= 2 and len(w & want) < 2 and all(len(w & c) / max(1, min(len(w), len(c))) < .25 for c in called) and t["name"] not in {x["name"] for x in tools}
    if kind == "called" and rng.random() < .15:   # the right tool is not on offer: every answer is "no", or "none of these"
        tools = [t for t in tools if t["name"] not in hit and all(len(words(t["name"] + " " + t.get("description", "")) & c) / max(1, len(c)) < .25 for c in called)]; hit, kind = set(), "none_fits"
    form = "pick" if (len(hit) == 1 or kind == "none_fits") and rng.random() < .35 else rng.choice(("listed", "listed", "described"))
    target = rng.choice((0, 0, 4, 6, 8, 12) if form == "listed" else (4, 6, 8, 12, 16, 24)); extra = []
    target = max(target, 0 if tools else 4)
    near = lambda t: max([len(words(t["name"] + " " + t.get("description", "")) & c) for c in called] + [0]) + len(words(t["name"] + " " + t.get("description", "")) & want)
    for _ in range(target * 2):
        if len(tools) + len(extra) >= target: break
        ok = [t for t in rng.sample(pool, 12) if unrelated(t) and t["name"] not in {x["name"] for x in extra}]
        if ok: extra.append(max(ok, key=near) if rng.random() < .6 else ok[0])   # more than half share a word or two with the request or the right tool
    cand = tools + extra; rng.shuffle(cand)
    if form == "pick" and len(cand) < 2: form = "listed"
    chat = turns if len(turns) > 1 or rng.random() < .5 else request
    desc = lambda t: (t.get("description") or t["name"]).strip()[:400]
    if form == "pick":
        named = rng.random() < .6; keys = {t["name"]: (t["name"] if named else f"option_{i:02d}") for i, t in enumerate(cand)}
        crit = {keys[t["name"]]: desc(t) if named else f"{t['name']}: {desc(t)}" for t in cand}; gold = {keys[t["name"]]: float(t["name"] in hit) for t in cand}
        if kind == "none_fits" or rng.random() < .45:
            k = rng.choice(("none", "no_tool", "none_of_these")) if named else f"option_{len(cand):02d}"
            crit[k] = rng.choice(("None of these tools fits the request.", "No listed tool can do this.", "None of the above.")); gold[k] = float(kind == "none_fits")
        qs, g, state = {"tool": {"type": "choice", "instructions": rng.choice(PICK), "criteria": crit}}, {"tool": gold}, chat
    else:
        wording = rng.choice({"not_yet": NOW, "in_steps": ANY}.get(kind, NOW + ANY)); forms = rng.choice([None] + TOOL_YES_NO); style = rng.randrange(4); qs, g = {}, {}
        for i, t in enumerate(cand):
            q = wording.format(n=t["name"])
            if form == "described": q = rng.choice((f"Tool {t['name']}: {desc(t)}\n{q}",)) if style != 3 else {"tool": t["name"], "description": desc(t), "task": q}
            k = slug(t["name"], i, rng, style); k = k if k not in qs else f"{k}_{i}"; qs[k], g[k] = yesno(q, t["name"] in hit, forms)
        state = {rng.choice(("conversation", "dialogue", "messages")) if isinstance(chat, list) else "request": chat, rng.choice(("tools", "functions", "available_tools")): cand} if form == "listed" else chat
    if len(json.dumps(state)) + len(json.dumps(qs)) > max_chars: return None
    return {"id": f"lists-{rid}", "source": f"lists/{src}-{form}", "variant": "canonical", "weight": 1.0, "record": {"state": state, "questions": qs}, "gold": g}


# --- checklists -----------------------------------------------------------------------------------------------------------------------------

ASK = ["{q}\nCandidate: {o}\nIs this candidate right?", "Question: {q}\nProposed answer: {o}\nAnswer yes only if the proposed answer is right.", "{q} Is it \"{o}\"?"]
ASK_QA = ["Is this the right answer to the question?\n{o}", "Proposed answer: {o}\nAnswer yes only if it is right.", "Candidate: {o}\nIs this candidate correct?"]
ASK_LABEL = ["Does the label \"{o}\" fit?", "Is \"{o}\" the right label here?", "Decide whether \"{o}\" applies. Answer yes only if it does.", "Candidate label: {o}\nMark yes if it is the right one, no otherwise."]
ASK_STACK = ["Does at least one of the items fit \"{o}\"?", "Is \"{o}\" the right label for any item in the list?", "Mark yes if \"{o}\" is present among the items, no otherwise."]


def check_record(items, src, rid, rng):
    """items: [(state, question, options, index of the right option)] from one source; more than one item means a stacked record."""
    q = items[0][1]; opts = items[0][2]; right = {it[2][it[3]] for it in items}; generic = bool(GENERIC.search(q)); n = rng.choice((4, 6, 8, 12, 16, 24))
    keep = set(right) if len(items) > 1 or rng.random() < .67 else set()
    if keep and rng.random() < .4: n = min(n, len(opts) - 1)   # otherwise a list one short of its source's options would always be all "no"
    wrong = [o for o in opts if o not in right]; rng.shuffle(wrong); cand = list(keep) + wrong[:max(2, n - len(keep))]; rng.shuffle(cand)
    if len(cand) < 2: return None
    ask = rng.choice(ASK_STACK if len(items) > 1 else ASK if not generic else ASK_QA if ANSWERS.search(q) else ASK_LABEL); forms = rng.choice([None] + YES_NO); style = rng.randrange(4) if max(map(len, cand)) <= 40 else rng.randrange(1, 4); qs, g = {}, {}
    if len(items) > 1 and not generic: ask = "Question asked about each item: {q}\n" + ask
    for i, o in enumerate(cand):
        k = slug(o, i, rng, style); k = k if k not in qs else f"{k}_{i}"; qs[k], g[k] = yesno(ask.format(q=q, o=o), o in keep, forms)
    state = items[0][0] if len(items) == 1 else {"items": [it[0] for it in items]}
    return {"id": f"lists-check-{rid}", "source": f"lists/check-{'stack' if len(items) > 1 else 'single'}", "variant": "canonical", "weight": 1.0, "origin": src, "record": {"state": state, "questions": qs}, "gold": g}


def checks(by_source, n, rng):
    """About n records, the same cap for every source; a quarter of the short-text label sources' records are stacks."""
    out, cap = [], 1
    while sum(min(len(v), cap) for v in by_source.values()) < n * 1.05 and cap < 5000: cap += 1
    for s, items in sorted(by_source.items()):
        k = i = 0
        while k < cap and i < len(items):
            first = items[i]; same = [x for x in items[i + 1:i + 6] if set(x[2]) == set(first[2])]; m = rng.choice((1, 1, 1, 2, 3, 4))
            use = [first] + same[:m - 1] if m > 1 and len(first[2]) >= 8 and all(len(json.dumps(x[0])) < 900 for x in [first] + same) else [first]
            r = check_record(use, s, f"{s}-{i}", rng); i += len(use)
            if r: out.append(r); k += 1
    rng.shuffle(out); return out[:n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("toolace"); ap.add_argument("hermes"); ap.add_argument("src"); ap.add_argument("broad"); ap.add_argument("out"); ap.add_argument("--avoid", nargs="+", required=True)
    ap.add_argument("--tools", type=int, default=5000); ap.add_argument("--checks", type=int, default=5000); ap.add_argument("--heldout-tools", type=int, default=400); ap.add_argument("--heldout-checks", type=int, default=300)
    ap.add_argument("--seed", type=int, default=4); a = ap.parse_args(); rng = random.Random(a.seed); why = collections.Counter()
    bad, short, taken = set(), set(), set()   # 13-word runs of every text in the tests (questions too: tool catalogues sit there), and their short requests whole
    for p in a.avoid:
        for l in opener(p):
            taken |= set(tool_keys({k: v for k, v in json.loads(l).items() if k in ("state", "questions")}))
            for s in texts({k: v for k, v in json.loads(l).items() if k not in ("id", "source", "family", "metadata", "_evaluation")}):
                bad |= grams(s)
                if 12 <= len(s) <= 400: short.add(" ".join(s.lower().split()))
    def clean(r):
        for s in texts(r["record"]):
            if grams(s) & bad or (len(s) >= 25 and " ".join(s.lower().split()) in short): why["shares text with a test set: " + r["source"].split("-")[0]] += 1; return False
        return True
    def build(items, src, n):
        n0 = len(items := list(items)); items = [it for it in items if not any(tool_key(t) in taken for t in it[2])]; why[f"a tool of a test set: {src}"] += n0 - len(items)
        pool = [t for it in items for t in it[2]]; rng.shuffle(items); out = []
        for it in items:
            if len(out) >= n: break
            r = tool_record(it, pool, rng, src)
            if r is None: why["too long"] += 1
            elif clean(r): out.append(r)
        return out
    tools = build(toolace(a.toolace), "toolace", a.tools)
    held_h = list(hermes(a.hermes)); held_tools = build([x for x in held_h if x[0].startswith("hermes")], "hermes", a.heldout_tools * 2 // 3); held_tools += build([x for x in held_h if x[0].startswith("glaive")], "glaive", a.heldout_tools - len(held_tools))
    # checklists for training: items build_broad.py did not take, never from its held-out families
    held = {family(s) for s in json.load(open(f"{a.broad}/stats.json"))["heldout_sources"]}; key = lambda s: s if isinstance(s, str) else json.dumps(s, sort_keys=True); used = {key(json.loads(l)["record"]["state"]) for l in open(f"{a.broad}/broad.jsonl")}
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(a.src + "/data/train-*.parquet")):
        t = pq.read_table(f, columns=["kind", "options", "target", "source", "license_use", "question", "state"]); t = t.filter(pc.and_(pc.equal(t["license_use"], "commercial"), pc.equal(t["kind"], "choice")))
        for r in t.to_pylist():
            s, o = r["source"], r["options"]
            if SKIP.search(s) or FUZZY.search(s) or family(s) in held or len(o) < 4 or max(r["target"]) < .99 or len(set(o)) != len(o) or key(r["state"]) in used or len(key(r["state"])) > 9000: continue
            by[s].append((r["state"], r["question"], o, max(range(len(o)), key=lambda i: r["target"][i])))
    for s in sorted(by): rng.shuffle(by[s])
    check = [r for r in checks(by, int(a.checks * 1.06), rng) if clean(r)][:a.checks]
    hb = collections.defaultdict(list)
    for l in open(f"{a.broad}/broad-heldout.jsonl"):
        r = json.loads(l)
        for q, x in r["record"]["questions"].items():
            g = r["gold"][q]
            if x["type"] == "choice" and len(g) >= 4 and max(g.values()) >= .99 and not FUZZY.search(r["source"]):
                o = [v or k for k, v in x["criteria"].items()]; hb[r["source"].split("/", 1)[1]].append((r["record"]["state"], x["instructions"], o, list(x["criteria"]).index(max(g, key=g.get))))
    held_check = checks(hb, a.heldout_checks, rng)
    train, test = tools + check, held_tools + held_check; rng.shuffle(train); os.makedirs(a.out, exist_ok=True)
    assert len({r["id"] for r in train + test}) == len(train) + len(test)
    for r in train + test:
        for q, x in r["record"]["questions"].items():
            g = r["gold"][q]; assert abs(sum(g.values()) - 1) < 1e-6 and set(g) == ({"true", "false"} if x["type"] == "noul" else set(x["criteria"])), r["id"]
    for n, rs in (("lists", train), ("lists-heldout", test)):
        with open(f"{a.out}/{n}.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    def summary(rs):
        d = collections.defaultdict(lambda: collections.Counter())
        for r in rs:
            c = d[r["source"]]; c["records"] += 1
            if len(r["gold"]) == 1 and "tool" in r["gold"]: c["pick"] += 1; continue
            y = sum(g.get("true", g.get("yes", g.get("call", 0))) for g in r["gold"].values()); c["questions"] += len(r["gold"]); c["yes"] += int(y); c["all_no"] += y == 0; c["several_yes"] += y > 1
        return {k: dict(v) for k, v in sorted(d.items())}
    st = {"train": summary(train), "heldout": summary(test), "check_sources": len(by), "dropped": why}; json.dump(st, open(a.out + "/lists-stats.json", "w"), indent=1); print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
