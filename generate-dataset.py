#!/usr/bin/env python3

# Dataset consists of samples of
# Input Dual mic audio 60s (2, 48000 * 60) containing RIR-ed multi-sourced speech + music + sfx
# NB: currently 30s to fit in VRAM
# Output: Pre-quantizer mimi of voice (
# Original dataset is dnr_v3's separated tracks

import numpy as np
import numpy.matlib
from math import ceil
import torchaudio
import random
import math
import torch
import sys

import moshi.models
from pathlib import Path
from tqdm import tqdm
from torchaudio.functional import resample

samples = [(p.name, p) for p in Path("/mnt/speechseparation/datasets/dnr_v3/multi/flac/train").iterdir() if p.is_dir()]

import gpuRIR
gpuRIR.activateMixedPrecision(False)
gpuRIR.activateLUT(True)

info = moshi.models.loaders.CheckpointInfo.from_hf_repo("kyutai/stt-1b-en_fr")
mimi = info.get_mimi()
mimi.eval()
mimi = mimi.to('cuda')

def load_audio(p):
    split = range(48000 * 30)
    wav, sample_rate = torchaudio.load(p)
    assert sample_rate == 48000
    wav = wav[:,split]
    wav = wav.to('cuda')

    wav = wav.unsqueeze(0)
    return wav

def load_audioset(p):
    speech = load_audio(p / 'speech.flac')
    noise1 = load_audio(p / 'sfx_bg.flac')
    noise2 = load_audio(p / 'sfx_fg.flac')
    noise3 = load_audio(p / 'music.flac')
    return speech, noise1, noise2, noise3

def mimi_encode(x):
    x = mimi.encoder(x)
    (x, ) = mimi.encoder_transformer(x)
    x = mimi.downsample(x)
    return x

# Create a random RIR
# output is of format [nSources; nMic; T]
# nSources is 4 (think 1st is actual speech, 2nd, 3nd and 4th are source of noises)
# nMic is 2
# T is fixed at one second (48000)
def create_rir():
    room_sz = [  # Size of the room [m]
            random.uniform(2, 6),
            random.uniform(2, 6),
            random.uniform(1.8, 3.4)
    ]
    # pos_src[0] is speech
    # Speech source can be a standing adult
    # A sitting adult
    # A child
    # Maybe we can try to make something more clever, but idk
    pos_src = []
    for i in range(4):
        x = random.uniform(0, room_sz[0])
        y = random.uniform(0, room_sz[1])
        z = random.uniform(0, room_sz[2])
        pos_src.append([x,y,z])

    pos_src = np.array(pos_src)

    # Receivers are two mics with constant distance between them, aligned horizontally
    # Let's assume mics are usually at lower than 1m
    mic_height = random.uniform(0, min(1,room_sz[2]))
    # Distance between mics. Expected 7cm but be lenient
    # This helps getting robust against temperature (sound speed changes)
    mic_dst = random.uniform(0.04, 0.09)
    mic1_x = random.uniform(mic_dst, room_sz[0] - mic_dst)
    mic1_y = random.uniform(mic_dst, room_sz[1] - mic_dst)
    mic2_angle = random.uniform(0, 2*math.pi)
    mic2_x = mic1_x + mic_dst * math.cos(mic2_angle)
    mic2_y = mic1_y + mic_dst * math.sin(mic2_angle)


    nb_rcv = 3 # Number of receivers
    pos_rcv = np.array([[mic1_x, mic1_y, mic_height], [mic2_x, mic2_y, mic_height]])
    mic_pattern = "omni" # Receiver polar pattern

    # Note: Typical absorption of walls is 0.1-0.5,
    # and yes the typical empty room reverbs a lot
    # But the typical room isn't empty, which reduces reverb significantly
    # Let's fake it at 0.9 wall absorption
    abs_weights = []
    for i in range(6):
        abs_weights.append(random.uniform(0.9, 0.98))

    T60 = 1.0 # Time for the RIR to reach 60dB of attenuation [s]
    att_diff = 15.0 # Attenuation when start using the diffuse reverberation model [dB]
    att_max = 60.0 # Attenuation at the end of the simulation [dB]
    fs = 48000.0 # Sampling frequency [Hz]

    beta = gpuRIR.beta_SabineEstimation(room_sz, T60, abs_weights=abs_weights) # Reflection coefficients
    Tdiff= gpuRIR.att2t_SabineEstimator(att_diff, T60) # Time to start the diffuse reverberation model [s]
    Tmax = gpuRIR.att2t_SabineEstimator(att_max, T60)    # Time to stop the simulation [s]
    nb_img = gpuRIR.t2n( Tdiff, room_sz )   # Number of image sources in each dimension
    RIRs = gpuRIR.simulateRIR(room_sz, beta, pos_src, pos_rcv, nb_img, Tmax, fs, mic_pattern=mic_pattern)
    return RIRs

def next_higher_power_of_2(x):
    if x <= 0:
        return 1
    # Compute the next higher power of 2
    return 2 ** (math.floor(math.log2(x)) + 1)

def convolve(signal, ir):
    o_shape1 = signal.shape
    o_shape2 = ir.shape

    fft_width = ir.shape[-1]
    fft_width = next_higher_power_of_2(fft_width)

    signal = signal.reshape(-1, o_shape1[-1])
    ir = ir.reshape(-1, o_shape2[-1])
    signal = torch.stft(signal, n_fft=fft_width, return_complex=True, window = torch.hann_window(fft_width).to('cuda'), pad_mode='constant')
    # Note: no window. yes. that's on purpose. IR already starts at 0 and finishes at ~0
    ir = torch.stft(ir, n_fft=fft_width, hop_length=fft_width, return_complex=True, pad_mode='constant')
    signal = signal * ir
    signal = torch.istft(signal, n_fft=fft_width, window = torch.hann_window(fft_width).to('cuda'))
    signal = signal.reshape((o_shape1[0], o_shape1[1], -1))
    return signal

def convolve2(signal, ir):
    o_shape1 = signal.shape
    o_shape2 = ir.shape

    signal = signal[:, 1:, :].permute( (1, 0, 2) )
    audios = torch.nn.functional.conv1d(signal, ir.permute( (1, 0, 2)))
    return audios

for (name, path) in tqdm(samples):
    rir = create_rir()
    rir = torch.tensor(rir)
    rir = rir.to('cuda')
    # Prefer odd kernel size
    if (rir.shape[-1] % 2) == 0:
        rir = rir[:, :, :-1]
    speech, noise1, noise2, noise3 = load_audioset(path)
    audios = torch.cat((speech * 4, noise1, noise2, noise3), dim=0)
    #audios = torch.cat((speech * 10, torch.zeros_like(speech), torch.zeros_like(speech),torch.zeros_like(speech)), dim=0)
    # This shows the per-mic latency (in samples) added by the room
    #for r in rir:
    #    a1 = torch.argmax(r[0])
    #    a2 = torch.argmax(r[1])
    #    print("argmax", a1.item(), a2.item(), "rir", r[0, a1].item(), r[1, a2].item())

    # Duplicate audio because rir has two output channels
    audios = torch.cat((audios, audios), dim = 1)
    #audios = convolve(audios, rir)
    audios = convolve2(audios, rir)
    audios = torch.mean(audios, dim = 0)
    #print("range", audios.max().item(), audios.min().item(), "speech", speech.max().item(), speech.min().item())
    audios = resample(audios, 48000, 24000)
    to_drop = audios.shape[-1] % 1920 # mimi frame size
    audios = audios[:, :-to_drop]
    torch.save(audios, f"dataset/{name}_audios.torch")
    speech = resample(speech, 48000, 24000)
    speech = speech[:, :, :audios.shape[-1]]
    speech_mimi = mimi_encode(speech)
    torch.save(speech_mimi, f"dataset/{name}_mimi.torch")
