import json, os, re, subprocess, sys, tempfile, time, urllib.request
import pandas as pd
SP = os.path.dirname(os.path.abspath(__file__))
OUT = f"{SP}/eval_results.jsonl"
URL = "http://127.0.0.1:8686/v1/chat/completions"
MODELS = {"stock": "qwen3.8-next-strata-gpu0-dflash2-stock", "looped": "qwen3.8-next-strata-gpu0-dflash2-looped"}

def load_tasks():
    T = {}
    he = pd.read_parquet(f"{SP}/data/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet")
    T["humaneval"] = [dict(id=r.task_id, prompt=("Complete the following Python function. Reply with the complete function in a single ```python code block and nothing else.\n\n" + r.prompt), meta=dict(code=r.prompt, test=r.test, entry=r.entry_point), max_tokens=768) for r in he.itertuples()]
    g = pd.read_parquet(f"{SP}/data/gsm8k/main/test-00000-of-00001.parquet").head(200)
    T["gsm8k"] = [dict(id=f"gsm{i}", prompt=r.question + "\n\nSolve step by step. End with a final line of the form 'Answer: <number>'.", meta=dict(ans=r.answer.split("####")[-1].strip().replace(",", "")), max_tokens=1024) for i, r in enumerate(g.itertuples())]
    rows = [json.loads(l) for l in open(f"{SP}/data/MATH-500/test.jsonl")]
    hard = [r for r in rows if r.get("level", 0) >= 4][:100]
    T["math500"] = [dict(id=r["unique_id"], prompt=r["problem"] + "\n\nReason step by step and put your final answer in \\boxed{}.", meta=dict(ans=r["answer"]), max_tokens=2048) for r in hard]
    return T

def chat(model, prompt, max_tokens):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0}).encode()
    for attempt in range(3):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=900))
            return r["choices"][0]["message"]["content"] or "", r["usage"]["completion_tokens"], r["choices"][0].get("finish_reason")
        except Exception as e:
            err = str(e); time.sleep(5)
    return "ERROR " + err, 0, "error"

def grade_he(text, meta):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    prog = (code if f"def {meta['entry']}" in code else meta["code"] + code) + "\n\n" + meta["test"] + f"\n\ncheck({meta['entry']})\n"
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py"); open(p, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, timeout=15)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False

def last_number(s):
    n = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return n[-1].replace(",", "").rstrip(".") if n else None

def grade_gsm(text, meta):
    m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    a = (m[-1].replace(",", "") if m else last_number(text))
    try: return a is not None and abs(float(a) - float(meta["ans"])) < 1e-6
    except: return False

def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    i += 7; d = 1; j = i
    while j < len(s) and d:
        d += (s[j] == "{") - (s[j] == "}"); j += 1
    return s[i:j - 1]

def norm(a):
    if a is None: return None
    a = a.strip().replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    a = a.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("$", "")
    a = re.sub(r"\\text\{(.*?)\}", r"\1", a); a = a.replace(" ", "").rstrip(".")
    a = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", a)
    return a

def grade_math(text, meta):
    return norm(boxed(text)) is not None and norm(boxed(text)) == norm(meta["ans"])

GRADE = {"humaneval": grade_he, "gsm8k": grade_gsm, "math500": grade_math}

def main():
    which = sys.argv[1:] or ["stock", "looped"]
    T = load_tasks()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT): d = json.loads(l); done.add((d["model"], d["task"], d["id"]))
    for mk in which:
        for task in ["humaneval", "gsm8k", "math500"]:
            items = T[task]
            if os.environ.get('SUBSET'):
                sub = json.load(open(os.environ['SUBSET'])); keep = set(sub.get(task, [])); items = [it for it in items if it['id'] in keep]
            n0 = sum((mk, task, it["id"]) in done for it in items)
            print(f"[{mk}/{task}] {len(items)} items, {n0} already done", flush=True)
            t0 = time.time()
            for k, it in enumerate(items):
                if (mk, task, it["id"]) in done: continue
                text, ntok, fin = chat(MODELS[mk], it["prompt"], it["max_tokens"])
                ok = GRADE[task](text, it["meta"])
                with open(OUT, "a") as f: f.write(json.dumps(dict(model=mk, task=task, id=it["id"], ok=bool(ok), tokens=ntok, finish=fin, text=text)) + "\n")
                if (k + 1) % 10 == 0: print(f"  {mk}/{task} {k+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
    print("EVALDONE", flush=True)
main()
