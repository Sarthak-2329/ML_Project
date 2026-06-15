import numpy as np
import librosa
import scipy.signal as signal

def apply_chebyshev_lowpass(y, orig_sr, cutoff_hz, order=8, rp=0.1):
    """8th-order Chebyshev lowpass filter."""
    nyquist = orig_sr / 2
    normal_cutoff = cutoff_hz / nyquist
    sos = signal.cheby1(order, rp, normal_cutoff, btype='low', output='sos')
    return signal.sosfilt(sos, y)

def load_audio_segment(path, target_sr, offset=0.0, duration=None):
    y, orig_sr = librosa.load(path, sr=None, mono=True, offset=offset, duration=duration)
    # Apply anti-aliasing filter if downsampling
    if target_sr < orig_sr:
        y = apply_chebyshev_lowpass(y, orig_sr, orig_sr/2)
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
    else:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
    return y

def pad_or_truncate(y, max_len):
    if len(y) >= max_len:
        return y[:max_len]
    else:
        return np.pad(y, (0, max_len - len(y)), 'constant')

def time_shift(y, sr, max_shift_ms=350):
    shift = int(np.random.uniform(-max_shift_ms, max_shift_ms) * sr / 1000)
    if shift > 0:
        y = np.roll(y, shift)
        y[:shift] = 0
    elif shift < 0:
        y = np.roll(y, shift)
        y[shift:] = 0
    return y

def add_noise(y, max_amp=0.2):
    noise = np.random.uniform(-max_amp, max_amp, len(y))
    return y + noise

def extract_mfcc(y, sr, n_mfcc=40, n_fft=512, hop_length=256):
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc,
                                n_fft=n_fft, hop_length=hop_length)