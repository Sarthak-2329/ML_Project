import torch
from torch.utils.data import Dataset
import random
import numpy as np
from .preprocessing import load_audio_segment, pad_or_truncate, time_shift, add_noise, extract_mfcc
from config import cfg

class SERDataset(Dataset):
    def __init__(self, samples, label_to_id, augment=False):
        self.samples = samples
        self.label_to_id = label_to_id
        self.augment = augment
        self.sr = cfg.sample_rate
        self.max_len = cfg.max_length
        self.n_mfcc = cfg.n_mfcc
        self.n_fft = cfg.n_fft
        self.hop = cfg.hop_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        y = load_audio_segment(s['path'], self.sr, s.get('start',0), s.get('duration'))
        y = pad_or_truncate(y, self.max_len)

        if self.augment:
            aug = random.choice(['none', 'shift', 'noise'])
            if aug == 'shift':
                y = time_shift(y, self.sr)
            elif aug == 'noise':
                y = add_noise(y)

        mfcc = extract_mfcc(y, self.sr, self.n_mfcc, self.n_fft, self.hop)
        mfcc_tensor = torch.from_numpy(mfcc).float().unsqueeze(0)
        label_id = self.label_to_id[s['label']]
        return mfcc_tensor, torch.tensor(label_id, dtype=torch.long)