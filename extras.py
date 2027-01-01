"""Synthetic demos and portable exports for the local research application."""
import csv, io, zipfile, base64, os
import numpy as np
from scipy.io import savemat
from flask import session, request


def demo_file(path, conditions, day=0):
    rng = np.random.default_rng(310 + day + conditions*100)
    iti = 10 if conditions == 1 else 30
    data = {}
    for i in range(30):
        cid = i % conditions + 1
        end = 12000 + iti*1000
        signal = np.zeros(end+1, dtype=np.uint8)
        n = 18 + day*2 if cid == 1 else 15-day
        times = np.sort(rng.choice(np.arange(2200, 11500, 130), n, replace=False))
        anticipatory = rng.choice(np.arange(300, 2100, 150), rng.integers(0, 5), replace=False)
        baseline = rng.integers(end-3000, end-10,
                        size=rng.integers(0, 5))
        for t in np.r_[times, anticipatory, baseline]:
            signal[t:t+8] = 1
        rewards = times[::4]+20
        codes = np.r_[23,24,np.full(len(rewards),27),18]
        event_times = np.r_[200,2200,rewards,end]
        trial = dict(AnalogData=dict(SampleInterval=1, Button=dict(Btn1=signal)), BehavioralCodes=dict(CodeNumbers=codes,CodeTimes=event_times))
        if conditions > 1: trial['Condition'] = cid
        data[f'Trial{i+1}'] = trial
    savemat(path,data,do_compression=True)


def csv_text(headers, rows):
    out=io.StringIO(); writer=csv.writer(out); writer.writerow(headers)
    for row in rows:
        writer.writerow([("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v) for v in row])
    return out.getvalue()
