import json, sys, time, urllib.request, hashlib, re
port, tag, scratch = sys.argv[1], sys.argv[2], sys.argv[3]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"
def metrics():
    try: txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
    except Exception: return {}
    out = {}
    for line in txt.splitlines():
        m = re.match(r'(vllm:spec_decode_num_(?:accepted_tokens|drafts|draft_tokens))_total(?:\{[^}]*\})?\s+([\d.e+]+)', line)
        if m: out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(2))
    return out
def run(name, body):
    body = dict(body); body["model"] = "q"; body["stream"] = True; body["stream_options"] = {"include_usage": True}
    m0 = metrics()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t_first = t_last = None; usage = None; text = []; t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                if piece:
                    now = time.perf_counter()
                    if t_first is None: t_first = now
                    t_last = now; text.append(piece)
    m1 = metrics()
    n = usage["completion_tokens"]; pp = usage["prompt_tokens"]
    dec = (t_last - t_first) / max(1, n - 1)
    acc = m1.get("vllm:spec_decode_num_accepted_tokens", 0) - m0.get("vllm:spec_decode_num_accepted_tokens", 0)
    drafts = m1.get("vllm:spec_decode_num_drafts", 0) - m0.get("vllm:spec_decode_num_drafts", 0)
    mlen = 1 + acc / drafts if drafts else 1.0
    h = hashlib.sha256("".join(text).encode()).hexdigest()[:12]
    print(f"{name:<16} {1/dec:8.2f} {1e3*dec:7.2f} {1e3*dec*mlen:7.2f} {mlen:5.2f} {pp:>7} {n:>6} ttft={1e3*(t_first-t0):8.0f}ms {h}", flush=True)
S = scratch
cases = [
 ("warmup", {"messages":[{"role":"user","content":"List the first 50 prime numbers."}],"max_tokens":128,"temperature":0.0}),
 ("short_code_g", {"messages":[{"role":"user","content":"Implement a complete C++20 lock-free ring buffer with unit tests and explain memory ordering choices."}],"max_tokens":1200,"temperature":0.0}),
 ("short_math_g", {"messages":[{"role":"user","content":"Write a thorough step-by-step derivation of the prime number theorem and Chebyshev bounds with numerical examples."}],"max_tokens":1200,"temperature":0.0}),
 ("smoke_budget_s", {"messages":[{"role":"user","content":"List every prime number below 3000, then give their sum."}],"max_tokens":8192,"temperature":1.0,"top_p":0.95,"top_k":20,"seed":42}),
]
lr = json.load(open(f"{S}/long_req.json")); lr.pop("model", None); lr["temperature"] = 0.0
import os
if not os.environ.get("QUICK") and not os.environ.get("NOLONG"): cases.append(("long_76k_g", lr))
elif os.environ.get("NOLONG"): pass
else: cases = cases[:2]
print(f"\n=== VLLM [{tag}] ===\n{'Case':<16} {'tok/s':>8} {'ms/tok':>7} {'ms/cyc':>7} {'mlen':>5} {'pp_n':>7} {'n':>6}")
for nm, b in cases: run(nm, b)
