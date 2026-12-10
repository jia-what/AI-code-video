import json,sys
from faster_whisper import WhisperModel
m=WhisperModel("large-v3",device="cpu",compute_type="int8",cpu_threads=4)
prompt="以下是普通话口播，简体中文，带标点。陈桂林影帝的演技练成了skill：轻蔑；委屈；不舍；惊恐；期待。喜怒哀惧，AI人物，提示词，锅盖头，阿星，功夫。"
import numpy as np,wave
w=wave.open("vo16k.wav");a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
segs,info=m.transcribe(a,language="zh",beam_size=5,word_timestamps=True,initial_prompt=prompt,vad_filter=False,condition_on_previous_text=True)
out=[]
for s in segs:
    d={"start":s.start,"end":s.end,"text":s.text,"words":[{"w":w.word,"s":w.start,"e":w.end,"p":w.probability} for w in s.words]}
    out.append(d); print(f"[{s.start:7.2f}-{s.end:7.2f}] {s.text}",flush=True)
json.dump(out,open("asr_raw.json","w"),ensure_ascii=False,indent=1)
print("DONE")
