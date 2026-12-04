"""可选音效轨：按 out/cues.json 用代码合成，单独输出，不混进成片。

声音都压得很低、偏闷，只做"贴着画面"的质感：
  hum        室外机运转的低频嗡声（白天到转速表段一直在，夜里也降不下去）
  relay_on   压缩机启动：继电器的轻微"咔"+ 一下闷响，随后短暂嗡声
  relay_off  压缩机停机：更轻的"咔"
  thud       转速表撞到下限：低沉闷响
  break      冷媒管断开：闷响 + 很短的泄气声

用法：python3 sfx.py out/cues.json out/sfx.wav 40
"""
import json
import sys
import wave

import numpy as np

SR = 48000
rng = np.random.default_rng(3)


def lowpass(x, cutoff):
    """加窗 sinc 低通（只用 numpy）。"""
    n = 255
    k = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * cutoff / SR * k) * np.hamming(n)
    return np.convolve(x, h / h.sum(), mode='same')


def env(n, attack, release):
    e = np.ones(n)
    a, r = int(attack * SR), int(release * SR)
    if a: e[:a] = np.linspace(0, 1, a)
    if r: e[-r:] *= np.linspace(1, 0, r)
    return e


def hum(dur, level):
    t = np.arange(int(dur * SR)) / SR
    wob = 1 + .06 * np.sin(2 * np.pi * .7 * t)
    tone = (np.sin(2 * np.pi * 48 * t) + .5 * np.sin(2 * np.pi * 96 * t) + .22 * np.sin(2 * np.pi * 144 * t)) * wob
    air = lowpass(rng.standard_normal(len(t)), 380) * 1.6
    return (tone * .55 + air * .45) * level


def thump(freq, dur, level):
    t = np.arange(int(dur * SR)) / SR
    body = np.sin(2 * np.pi * freq * t * (1 - .15 * t / dur)) * np.exp(-t * 18)
    return body * level


def click(level, cutoff=1800):
    n = int(.012 * SR)
    x = rng.standard_normal(n) * np.exp(-np.arange(n) / (.0015 * SR))
    return lowpass(np.pad(x, (0, 600)), cutoff) * level


def hiss(dur, level):
    n = int(dur * SR)
    x = lowpass(rng.standard_normal(n), 1400) * np.exp(-np.arange(n) / (.25 * SR))
    return x * env(n, .01, .2) * level


def place(buf, x, t):
    i = int(t * SR)
    j = min(len(buf), i + len(x))
    if j > i: buf[i:j] += x[:j - i]


def main(cues_path, out_path, duration):
    duration = float(duration)
    cues = json.load(open(cues_path))
    buf = np.zeros(int(duration * SR))

    # 室外机嗡声：1.8s 起转，夜里只轻一点（降不下去），转速表段结束前淡出
    h = hum(12.3 - 1.8, .05)
    tt = np.arange(len(h)) / SR + 1.8
    h *= np.interp(tt, [1.8, 2.8, 5.3, 6.4, 11.7, 12.3], [0, 1, 1, .8, .8, 0])
    place(buf, h, 1.8)

    for c in cues:
        t, g = c['t'], c.get('gain', 1)
        if c['name'] == 'relay_on':
            place(buf, click(.10 * g), t)
            place(buf, thump(70, .14, .14 * g), t + .004)
            hh = hum(.42, .045 * g) * env(int(.42 * SR), .04, .12)
            place(buf, hh, t + .01)
        elif c['name'] == 'relay_off':
            place(buf, click(.07 * g, 1500), t)
        elif c['name'] == 'thud':
            place(buf, thump(55, .35, .22 * g), t)
        elif c['name'] == 'break':
            place(buf, thump(60, .4, .25 * g), t)
            place(buf, hiss(.9, .05 * g), t + .03)

    # 整体再柔一点，限幅
    buf = lowpass(buf, 5000)
    peak = np.max(np.abs(buf)) or 1
    buf *= min(1, .35 / peak)  # 峰值约 -9 dBFS，整体很轻
    stereo = np.repeat((buf * 32767).astype(np.int16)[:, None], 2, axis=1)
    with wave.open(out_path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(stereo.tobytes())
    print('wrote', out_path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
