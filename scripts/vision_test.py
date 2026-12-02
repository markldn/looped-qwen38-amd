import base64,json,sys,time,urllib.request
import os
SP=os.environ.get('WORK','.')  # folder holding test_img.png
m=sys.argv[1]; b=base64.b64encode(open(SP+'/test_img.png','rb').read()).decode()
body=json.dumps({"model":m,"max_tokens":120,"temperature":0,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}},{"type":"text","text":"Describe the shapes and colors, and read the text in the image."}]}]}).encode()
t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8686/v1/chat/completions',body,{'Content-Type':'application/json'}),timeout=900))
print(m.split('dflash2-')[1],f'{time.time()-t:.1f}s'); print(r['choices'][0]['message']['content'][:400]); print(r['usage'])
