import json, random, sys
SP = sys.argv[1]
r = [json.loads(l) for l in open(f"{SP}/eval_results.jsonl") if json.loads(l)["model"] == "stock"]
random.seed(1); sub = {}; info = {}
for task, ctrl_n in [("humaneval", 30), ("gsm8k", 30), ("math500", 20)]:
    bad = [d["id"] for d in r if d["task"] == task and not d["ok"]]
    good = [d["id"] for d in r if d["task"] == task and d["ok"]]
    ctrl = random.sample(good, min(ctrl_n, len(good)))
    sub[task] = bad + ctrl; info[task] = (len(bad), len(ctrl))
json.dump(sub, open(f"{SP}/subset.json", "w")); json.dump({"bad": {t: [d['id'] for d in r if d['task']==t and not d['ok']] for t in sub}}, open(f"{SP}/stock_bad.json", "w"))
print(info)
