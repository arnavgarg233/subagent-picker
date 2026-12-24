"""Picks a model and effort for each Claude Code subagent. learn.py keeps correcting the numbers from your own jobs."""
import json, math, os, re, subprocess, sys, time

DATA = os.environ.get("CLAUDE_PLUGIN_DATA", os.path.expanduser("~/.claude/plugins/data/subagent-picker"))
MODELS, EFFORTS = ("haiku", "sonnet", "opus"), ("low", "medium", "high", "xhigh", "max")
BUILT_IN = {"", "general-purpose", "claude", "Explore", "Plan"}

# Public benchmarks per effort: (score %, $ per task, minutes per task), read 2026-12-23.
# code: FrontierCode 2.0. other: Artificial Analysis Intelligence Index v5.1. Some haiku and sonnet dollars are scaled from tokens.
BENCH = {
    "code": {
        "haiku":  [(10.6, .07, 2.6), (14.1, .10, 3.8), (19.3, .14, 5.3), (22.9, .23, 8.4), (28.9, .37, 13.4)],
        "sonnet": [(42.1, .48, 1.7), (46.6, .59, 2.1), (49.5, .96, 3.7), (52.1, 1.61, 6.6), (52.0, 3.79, 15.7)],
        "opus":   [(56.2, 1.28, 3.2), (56.0, 1.35, 3.4), (55.7, 1.82, 4.6), (57.6, 3.12, 8.1), (56.0, 12.7, 36)]},
    "other": {
        "haiku":  [(17, .32, 2.9), (22, .57, 5.1), (26, .88, 7.9), (31, 1.33, 11.2), (34, 2.28, 18.4)],
        "sonnet": [(46, .57, 2.7), (49, .74, 3.5), (54, 1.42, 5.9), (57, 2.83, 10.2), (59, 7.96, 21.9)],
        "opus":   [(58.7, 1.44, 4.3), (58.9, 1.62, 4.6), (61.2, 2.12, 5.9), (62.0, 3.35, 9), (64.8, 11.5, 26.3)]},
}
# Corrections to those numbers, one per feature below. They start from about 2,400 of the author's jobs and move with yours.
START = {"ok": [0, -.33, -.10, 0, .06, 0], "usd": [-.78, -1.34, -.26, -.13, .37, .74], "sec": [-.92, -.76, .10, -.04, .63, .99]}

# Judgment calls, not measurements.
EASIEST, HARDEST = .99, .40                         # how often Opus high is right at difficulty 1 and 10
WRONG = {"normal": 25, "high": 100}                 # dollars a wrong answer costs you; low stakes run from $1 to $10
MINUTE = .03                                        # dollars a minute of waiting costs you
HARD = 8                                            # from here up: Opus xhigh or max, or no Haiku if the stakes are low

RULE = """When you launch a subagent, leave out model and effort and start its description with a tag: [difficulty kind stakes].
Difficulty runs from 1 (one lookup) to 10 (expert work that often fails). Kind is code or other. Stakes are low, normal or high: how bad a wrong answer would be.
Examples: [2 other low], [5 code normal], [9 code high]. A hook turns the tag into a model and effort. Name a model yourself only when the user asks for one."""


def logit(p):
    return math.log(p / (1 - p))


def features(model, effort, hard, kind):
    return [1, model == "haiku", model == "sonnet", EFFORTS.index(effort) - 2, hard - 5, kind == "code"]


def baseline(what, model, effort, hard, kind):
    """What the benchmarks alone say: log-odds of being right, log dollars or log seconds."""
    score, usd, minutes = BENCH[kind][model][EFFORTS.index(effort)]
    if what == "ok":
        slope = (logit(HARDEST) - logit(EASIEST)) / 9
        return logit(score / 100) - logit(BENCH[kind]["opus"][2][0] / 100) + logit(EASIEST) + (hard - 1) * slope
    return math.log(usd if what == "usd" else minutes * 60)


def weights():
    try:
        with open(f"{DATA}/weights.json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return START


def estimate(what, w, *job):
    x = baseline(what, *job) + sum(a * b for a, b in zip(w[what], features(*job)))
    return 1 / (1 + math.exp(-x)) if what == "ok" else math.exp(x)


def best(hard, kind, stakes, w=None):
    """The option with the lowest price + wait + risk of a wrong answer, which also means redoing the job on Opus high."""
    w = w or weights()
    wrong = WRONG.get(stakes) or 10 ** ((hard - 1) / 9)
    def price(option):
        return estimate("usd", w, *option, hard, kind) + estimate("sec", w, *option, hard, kind) / 60 * MINUTE
    wrong += price(("opus", "high"))
    def cost(option):
        return price(option) + (1 - estimate("ok", w, *option, hard, kind)) * wrong
    options = [(m, e) for m in MODELS for e in EFFORTS]
    if hard >= HARD:
        options = options[5:] if stakes == "low" else options[-2:]
    return min(options, key=cost)


def read_tag(text):
    """(difficulty, kind, stakes) or None"""
    t = re.match(r"\s*\[(10|[1-9]) (code|other)(?: (low|normal|high))?\]", text or "")
    return t and (int(t[1]), t[2], t[3] or "normal")


def hook(job):
    tag = read_tag(job.get("description"))
    if not tag or job.get("model") or job.get("effort") or (job.get("subagent_type") or "") not in BUILT_IN:
        return
    model, effort = best(*tag)
    print(json.dumps({"systemMessage": f"Subagent: {model} {effort}", "hookSpecificOutput": {
        "hookEventName": "PreToolUse", "updatedInput": {**job, "model": model, "effort": effort}}}))


def learn_daily():
    """Start learn.py in the background if it has not run for a day."""
    os.makedirs(DATA, exist_ok=True)
    stamp = f"{DATA}/last_run"
    if os.path.exists(stamp) and time.time() - os.path.getmtime(stamp) < 86400:
        return
    open(stamp, "w").close()
    with open(f"{DATA}/learn.log", "w") as log:
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "learn.py")],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


if __name__ == "__main__":
    event = json.load(sys.stdin)
    if event["hook_event_name"] == "SessionStart":
        print(RULE)
    else:
        hook(event["tool_input"])
        learn_daily()
