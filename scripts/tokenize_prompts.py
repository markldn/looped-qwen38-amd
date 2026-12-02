"""Tokenize chat prompts for `strata --tokens-file`.  Usage: STRATA_DIR=... GGUF_SHARD1=... python3 tokenize_prompts.py OUTDIR"""
import os, sys
sys.path.insert(0, os.environ['STRATA_DIR'] + '/terminal/tools')
import strata_tokenizer as T
tok = T.Tokenizer.from_gguf(os.environ['GGUF_SHARD1'])
SP=sys.argv[1]
P={'code':"Write a Python function is_prime(n) and explain briefly how it works.",
   'math':"A train leaves at 3pm going 60 km/h; another leaves the same station at 4pm going 90 km/h in the same direction. When does the second catch up? Show the steps.",
   'chat':"Explain in three sentences why the sky is blue."}
for k,v in P.items():
    s=f"<|im_start|>user\n{v}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids=tok.encode(s,parse_special=True)
    open(f'{SP}/p_{k}.txt','w').write(', '.join(map(str,ids)))
    print(k,len(ids))
