"""Regression test: stop off the 500-step grid and compare with the actual A run."""
from argparse import Namespace
import csv, json, tempfile
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from .train import train

def main():
    with tempfile.TemporaryDirectory(dir='runs') as tmp:
        out=Path(tmp)
        def run(name,stop,resume=None):
            train(Namespace(variant='A',stop=stop,resume=resume,out=out/name,eager=False))
            return torch.load(out/name/'last.pt',map_location='cpu',weights_only=True)
        first=run('short',100)
        assert first['best_step'] is None
        continued=run('rest',500,out/'short/last.pt')
        assert continued['best_step']==500
        with open('runs/A/metrics.csv',newline='') as file:
            full={int(r['step']):r for r in csv.DictReader(file)}
        with (out/'rest/metrics.csv').open(newline='') as file:
            for row in csv.DictReader(file):
                k=int(row['step'])
                if k>100:
                    for key in ('grad_norm','loss','pred_power','data_power','p1','p2','p3','p4'):
                        assert row[key]==full[k][key],(k,key,row[key],full[k][key])
        assert continued['validation']==[float(full[500][k]) for k in ('coarse','mid','fine')]
        np.testing.assert_array_equal(np.asarray(Image.open(out/'rest/grid_000500.png')),
                                      np.asarray(Image.open('runs/A/grid_000500.png')))
        print('PASS: stop at 100, restore to 500, logged gradients/loss/power/probabilities, scores and preview match A.')
if __name__=='__main__': main()
