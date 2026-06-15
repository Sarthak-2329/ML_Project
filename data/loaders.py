import os
import glob
import re
import math
from pathlib import Path
from .preprocessing import make_sample  # we'll define make_sample here

# Emotion mappings (shared)
RAVDESS_EMOTION_MAP = {
    '01': 'neutral', '02': 'calm', '03': 'happiness', '04': 'sadness',
    '05': 'anger', '06': 'fear', '07': 'disgust', '08': 'surprise'
}
TESS_EMOTION_MAP = {
    'angry': 'anger', 'disgust': 'disgust', 'fear': 'fear',
    'happy': 'happiness', 'neutral': 'neutral', 'ps': 'surprise', 'sad': 'sadness'
}
CREMAD_EMOTION_MAP = {
    'ANG': 'anger', 'DIS': 'disgust', 'FEA': 'fear',
    'HAP': 'happiness', 'NEU': 'neutral', 'SAD': 'sadness'
}

def make_sample(path, label, start=0.0, duration=None):
    return {'path': path, 'label': label, 'start': start, 'duration': duration}

def scan_ravdess(root_path):
    samples = []
    seen = set()
    pattern = os.path.join(root_path, '**', '*.wav')
    for path in glob.glob(pattern, recursive=True):
        fname = os.path.basename(path)
        if fname in seen:
            continue
        parts = fname.replace('.wav', '').split('-')
        if len(parts) < 3 or parts[0] != '03':
            continue
        emo_code = parts[2]
        if emo_code in RAVDESS_EMOTION_MAP:
            samples.append(make_sample(path, RAVDESS_EMOTION_MAP[emo_code]))
            seen.add(fname)
    return samples

def scan_tess(root_path):
    samples = []
    seen = set()
    pattern = os.path.join(root_path, '**', '*.wav')
    for path in glob.glob(pattern, recursive=True):
        fname = os.path.basename(path)
        if fname in seen:
            continue
        folder = os.path.basename(os.path.dirname(path)).lower()
        for key, val in TESS_EMOTION_MAP.items():
            if key in folder:
                samples.append(make_sample(path, val))
                seen.add(fname)
                break
    return samples

def scan_cremad(root_path):
    samples = []
    pattern = os.path.join(root_path, '**', '*.wav')
    for path in glob.glob(pattern, recursive=True):
        parts = os.path.basename(path).replace('.wav', '').split('_')
        if len(parts) >= 3 and parts[2] in CREMAD_EMOTION_MAP:
            samples.append(make_sample(path, CREMAD_EMOTION_MAP[parts[2]]))
    return samples

def scan_iemocap(root_path, target_duration=3.5, slice_step=3.0):
    samples = []
    base = Path(root_path)
    keep_emotions = {'ang':'anger','hap':'happiness','exc':'happiness',
                     'sad':'sadness','neu':'neutral'}
    coder_emotions = {'anger':'anger','ang':'anger','happy':'happiness',
                      'happiness':'happiness','excited':'happiness','excitement':'happiness',
                      'sad':'sadness','sadness':'sadness','neutral':'neutral','neu':'neutral'}
    for session_dir in base.rglob("Session*"):
        if not session_dir.is_dir():
            continue
        wav_map = {p.stem: p for p in session_dir.rglob("*.wav")}
        for eval_file in session_dir.rglob("EmoEvaluation/*.txt"):
            with open(eval_file, 'r', encoding='utf-8', errors='ignore') as f:
                blocks = f.read().split('\n\n')
            for block in blocks:
                lines = [l.strip() for l in block.splitlines() if l.strip()]
                if not lines:
                    continue
                header = lines[0]
                match = re.match(r'^\[(?P<start>\d+\.\d+)\s*-\s*(?P<end>\d+\.\d+)\]\s+'
                                 r'(?P<file_id>Ses\d{2}[FM]_[A-Za-z]+?\d+(?:_\d+)?_[FM]\d{3})\s+'
                                 r'(?P<emo>[A-Za-z]+)\s+\[', header)
                if not match:
                    continue
                file_id = match.group('file_id')
                emo_code = match.group('emo').lower()
                label = keep_emotions.get(emo_code)
                if label is None:
                    continue
                # coder consensus
                coder_votes = []
                for line in lines[1:]:
                    if not line.startswith('C-'):
                        continue
                    payload = line.split(':', 1)[1]
                    for token in payload.split(';'):
                        token = token.strip().lower()
                        mapped = coder_emotions.get(token)
                        if mapped:
                            coder_votes.append(mapped)
                            break
                if len(coder_votes) < 2:
                    continue
                if coder_votes.count(label) < math.ceil(len(coder_votes)/2):
                    continue
                wav_path = wav_map.get(file_id)
                if not wav_path:
                    continue
                clip_duration = max(float(match.group('end')) - float(match.group('start')), 0.0)
                if clip_duration <= 0:
                    continue
                if clip_duration <= target_duration:
                    samples.append(make_sample(wav_path, label, 0.0, clip_duration))
                else:
                    start = 0.0
                    while start + target_duration <= clip_duration + 1e-8:
                        samples.append(make_sample(wav_path, label, start, start+target_duration))
                        start += slice_step
    return samples