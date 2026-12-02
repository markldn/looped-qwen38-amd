import json,time,sys,urllib.request
name=sys.argv[1]
Q={'code':"Write a Python function is_prime(n) and explain briefly how it works.",
 'math':"A train leaves at 3pm going 60 km/h; another leaves the same station at 4pm going 90 km/h in the same direction. When does the second catch up? Show the steps.",
 'chat':"Explain in three sentences why the sky is blue.",
 'long':"Write a detailed 600-word essay on the history of the printing press."}
for rep in range(2):
  for k,v in Q.items():
    body=json.dumps({'model':'x','messages':[{'role':'user','content':v}],'max_tokens':300,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}).encode()
    t=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8091/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=600))
    dt=time.time()-t; n=r['usage']['completion_tokens']
    print(f"{name} rep{rep} {k}: {n} tok in {dt:.1f}s = {n/dt:.1f} tok/s | {r['choices'][0]['message']['content'][:80]!r}",flush=True)
