import json, math, os, subprocess, sys
import learn, pick


def test_harder_and_riskier_jobs_get_stronger_models():
    rank = lambda *job: pick.MODELS.index(pick.best(*job, pick.START)[0])
    for kind in ("code", "other"):
        assert rank(2, kind, "low") < rank(5, kind, "high")
        assert pick.best(9, kind, "normal", pick.START)[1] in ("xhigh", "max")


def test_tag():
    assert pick.read_tag("[3 code low] rename a field") == (3, "code", "low")
    assert pick.read_tag("[10 other] prove it") == (10, "other", "normal")
    assert not pick.read_tag("[11 code] x") and not pick.read_tag("no tag")


def run(event, tmp_path):
    (tmp_path / "last_run").touch()         # keeps the daily learning from starting
    env = {**os.environ, "CLAUDE_PLUGIN_DATA": str(tmp_path)}
    return subprocess.run([sys.executable, "pick.py"], input=json.dumps(event), text=True, capture_output=True, check=True, env=env).stdout


def test_hook(tmp_path):
    job = {"description": "[9 code high] x", "prompt": "p", "run_in_background": True}
    go = lambda **extra: run({"hook_event_name": "PreToolUse", "tool_input": {**job, **extra}}, tmp_path)
    assert json.loads(go())["hookSpecificOutput"]["updatedInput"] == {**job, "model": "opus", "effort": "xhigh"}
    for extra in ({"model": "haiku"}, {"effort": "low"}, {"subagent_type": "my-reviewer"}, {"description": "no tag"}):
        assert not go(**extra)
    assert "[9 code high]" in run({"hook_event_name": "SessionStart"}, tmp_path)


def jobs(n, usd=1, **extra):
    row = dict(model="sonnet", effort="medium", hard=5, kind="code", ok=None, **extra)
    return [{**row, "usd": usd * pick.estimate("usd", pick.START, "sonnet", "medium", 5, "code")} for _ in range(n)]


def test_learns_what_your_jobs_cost():
    after = lambda n: pick.estimate("usd", {"usd": learn.fit("usd", jobs(n, usd=3))}, "sonnet", "medium", 5, "code")
    assert learn.fit("usd", []) == pick.START["usd"]
    assert after(0) < after(3) < after(200)
    assert math.isclose(after(200) / after(0), 3, rel_tol=.05)


def test_learns_which_model_fails():
    sonnet, opus = ([{**j, "model": m, "ok": ok} for j in jobs(60)] for m, ok in (("sonnet", 0), ("opus", 1)))
    haiku_gap, sonnet_gap = learn.fit("ok", sonnet + opus)[1:3]
    assert sonnet_gap < pick.START["ok"][2] - .3 and haiku_gap == pick.START["ok"][1]


def test_unnoticed_mistakes_do_not_make_everything_look_safe():
    good = [{**j, "model": m, "hard": hard, "ok": 1} for m in ("sonnet", "opus") for hard in (2, 5, 8) for j in jobs(100)]
    w = {**pick.START, "ok": learn.fit("ok", good)}
    for hard in (3, 5, 9):
        assert pick.best(hard, "code", "high", w)[0] == "opus"
