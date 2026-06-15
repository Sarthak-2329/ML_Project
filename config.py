import os

class Config:
    # Audio
    sample_rate = 16000
    target_duration = 3.5
    max_length = int(sample_rate * target_duration)
    n_mfcc = 40
    n_fft = 512
    hop_length = 256
    iemocap_slice_step = 3.0

    # Training
    batch_size = 24
    lr = 1e-3
    epochs = 500
    early_stop_patience = 10
    lr_scheduler_patience = 4
    lr_scheduler_factor = 0.5
    min_lr = 1e-5
    train_ratio = 0.8
    val_ratio = 0.1

    # Paths 
    data_root = '/kaggle/input/datasets'
    ravdess_path = os.path.join(data_root, 'uwrfkaggler/ravdess-emotional-speech-audio/audio_speech_actors_01-24')
    tess_path = os.path.join(data_root, 'ejlok1/toronto-emotional-speech-set-tess/TESS Toronto emotional speech set data')
    crema_d_path = os.path.join(data_root, 'ejlok1/cremad/AudioWAV')
    iemocap_path = os.path.join(data_root, 'sangayb/iemocap/IEMOCAP_full_release')

    # Output
    output_root = './results'

cfg = Config()