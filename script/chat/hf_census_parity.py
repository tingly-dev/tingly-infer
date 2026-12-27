"""Compare internal/chat's census goldens with HF Jinja reference renders.

Renders each ChatML census source's own chat template the way transformers'
apply_chat_template does (sandboxed Jinja, trim_blocks, lstrip_blocks) for
the census conversations, and compares the history after the system/tools
turn (the Go tool path writes its own declarations) with the goldens in the
working tree and at a base revision. Tool-call arguments are canonicalised on
both sides, since Infer replays the client's argument text verbatim.

Only cases whose golden changed against the base are listed: FIXED (now
matches HF), REGRESSED (matched HF before) or DIFFERS (neither; usually a
template the Go renderer approximates, e.g. one without tool support).

Needs jinja2. Run from the repository root:

    python3 -I script/chat/hf_census_parity.py [base-rev] [conv,...] [-v]
"""
import gzip, json, os, re, subprocess, sys
from jinja2.sandbox import ImmutableSandboxedEnvironment

def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
def raise_exception(m): raise Exception(m)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = lambda f: "15 Jan 2026"

SYS = "You are a helpful assistant."
TOOLS = [
 {"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"location":{"type":"string","description":"City name"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}},
 {"type":"function","function":{"name":"search_web","description":"Search the web.","parameters":{"type":"object","properties":{"query":{"type":"string"},"max_results":{"type":"integer"}},"required":["query"]}}}]
def call(i, city): return {"id": i, "type": "function", "function": {"name": "get_weather", "arguments": {"location": city, "unit": "celsius"}}}
CONVS = {
 "multi_turn": (False, [{"role":"system","content":SYS},{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"Paris. Café au lait ☕ is popular there."},{"role":"user","content":"And of Japan? 日本の首都は?"}]),
 "reasoning_history": (False, [{"role":"user","content":"What is 2+2?"},{"role":"assistant","reasoning_content":"Two plus two is four.","content":"4"},{"role":"user","content":"And 3+3?"}]),
 "tool_call_result": (True, [{"role":"system","content":SYS},{"role":"user","content":"What's the weather in Paris?"},{"role":"assistant","content":"","tool_calls":[call("call_1","Paris")]},{"role":"tool","name":"get_weather","tool_call_id":"call_1","content":'{"temperature":18,"condition":"cloudy"}'}]),
 "two_tool_results": (True, [{"role":"system","content":SYS},{"role":"user","content":"Weather in Paris and Rome?"},{"role":"assistant","content":"","reasoning_content":"I need both cities.","tool_calls":[call("call_1","Paris"),call("call_2","Rome")]},{"role":"tool","name":"get_weather","tool_call_id":"call_1","content":'{"temperature":18}'},{"role":"tool","name":"get_weather","tool_call_id":"call_2","content":'{"temperature":24}'}]),
 "tool_loop_then_user": (True, [{"role":"system","content":SYS},{"role":"user","content":"What's the weather in Paris?"},{"role":"assistant","content":"Let me check.","tool_calls":[call("call_1","Paris")]},{"role":"tool","name":"get_weather","tool_call_id":"call_1","content":'{"temperature":18}'},{"role":"assistant","content":"It is 18 °C in Paris."},{"role":"user","content":"Thanks. Search the web for museums there."}]),
}
CALL = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.S)
def canon(s):
    def f(m):
        try: return "<tool_call>\n" + json.dumps(json.loads(m.group(1)), ensure_ascii=False) + "\n</tool_call>"
        except Exception: return m.group(0)
    return CALL.sub(f, s)
def history(s):
    # Drop the system/tools turn: the Go tool path writes its own declarations.
    i = s.find("<|im_start|>user")
    return canon(s[i:]) if i >= 0 else None

def text(segs): return "".join(x["text"] for x in segs)
def load(path, rev):
    if rev: raw = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, check=True).stdout
    else: raw = open(path, "rb").read()
    return json.loads(gzip.decompress(raw))

src = "internal/chat/testdata/codec/sources"
args = [a for a in sys.argv[1:] if a != "-v"]
base = args[0] if args else "HEAD"
convs = set(args[1].split(",")) if len(args) > 1 else set(CONVS)
tot = {"old": 0, "new": 0, "n": 0, "declined": 0}
for f in sorted(os.listdir(src)):
    new = load(os.path.join(src, f), None)
    if not new.get("chat_template") or "<|im_start|>" not in new["chat_template"]: continue
    old = load(os.path.join(src, f), base)
    try: tmpl = env.from_string(new["chat_template"])
    except Exception as e:
        print("SKIP", new["source"], e, file=sys.stderr); continue
    for vi, v in enumerate(new["variants"]):
        think = dict(x.split("=") for x in v["variant"].split(","))
        if think.get("think") not in ("asis", "off", "on") or think.get("tools") == "template": continue
        kw = {} if think["think"] == "asis" else {"enable_thinking": think["think"] == "on"}
        for ci, c in enumerate(v["cases"]):
            if c["conv"] not in convs or not c.get("segments"): continue
            tools, msgs = CONVS[c["conv"]]
            try:
                hf = tmpl.render(messages=msgs, tools=TOOLS if tools else None, add_generation_prompt=True, bos_token="", eos_token="", **kw)
            except Exception as e:
                # The template declines this conversation (raise_exception).
                tot["declined"] += 1
                print(f"declined  {new['source']} {v['variant']} {c['conv']}: {e}", file=sys.stderr)
                continue
            want = history(hf)
            got_new = history(text(c["segments"]))
            got_old = history(text(old["variants"][vi]["cases"][ci]["segments"]))
            if want is None: continue
            tot["n"] += 1; tot["old"] += got_old == want; tot["new"] += got_new == want
            if got_old != got_new:
                tag = "FIXED" if got_new == want else ("REGRESSED" if got_old == want else "DIFFERS")
                print(f"{tag:9} {new['source']} {v['variant']} {c['conv']}")
                if tag != "FIXED" and "-v" in sys.argv:
                    print("  hf :", repr(want)); print("  new:", repr(got_new))
print(tot)
if tot["n"] == 0:
    sys.exit("no case rendered")
