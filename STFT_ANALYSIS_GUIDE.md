# STFT Quantitative Analysis Guide

## Overview

This application now includes a **lossless quantitative data pipeline** based on Short-Time Fourier Transform (STFT) analysis. This new feature allows you to:

1. **Perform STFT analysis once** per audio stem and save complete quantitative data (Magnitude & Phase)
2. **Reconstruct audio** perfectly from saved STFT data (proving lossless pipeline)
3. **Generate visualizations** (spectrograms, chromagrams) from pre-calculated STFT data
4. **Export data** for use in external tools (AI models, music reconstruction, etc.)

## Key Features

### Module 1: STFT Analysis & Data Export

For each audio stem, the system:
- Loads audio at **original sample rate** (no resampling)
- Performs STFT with configurable parameters
- Saves **Magnitude Matrix** as `.npy` file
- Saves **Phase Matrix** as `.npy` file  
- Saves **Metadata** as `.json` file (includes all parameters needed for reconstruction)

**Output Files (per stem):**
```
output/[track_name]/analysis/stft_data/
├── vocals_magnitude.npy      # Magnitude matrix
├── vocals_phase.npy           # Phase matrix
├── vocals_metadata.json       # STFT parameters & audio info
├── bass_magnitude.npy
├── bass_phase.npy
├── bass_metadata.json
└── ... (for each stem)
```

**Metadata Example:**
```json
{
  "sample_rate": 44100,
  "n_fft": 2048,
  "hop_length": 512,
  "win_length": 2048,
  "window": "hann",
  "original_dtype": "float32",
  "audio_length_samples": 5292000,
  "magnitude_shape": [1025, 10336],
  "phase_shape": [1025, 10336]
}
```

### Module 2: Audio Reconstruction

The system can reconstruct audio from saved STFT data:
- Loads magnitude, phase, and metadata
- Recombines into complex spectrogram: `S = Magnitude × e^(i×Phase)`
- Performs Inverse STFT (ISTFT) with exact original parameters
- Saves as high-fidelity WAV (24-bit PCM or FLOAT)

**This proves the data pipeline is lossless!**

### Module 3: STFT-Based Visualizations

All visualizations now use the **pre-calculated STFT data** as their source:

**STFT Spectrograms:**
- Converts magnitude to decibels
- Generates visualization with proper time/frequency axes
- Saves as PNG and CSV

**STFT Chromagrams:**
- Calculates chromagram directly from magnitude matrix
- Uses saved sample rate and FFT parameters
- Ensures consistency across all analyses

## Configuration

### Settings Window

Open **Settings** → **STFT Quantitative Analysis (NEW)** section:

**Analysis Options:**
- ☑ **Perform STFT Analysis** - Enable STFT data export (magnitude, phase, metadata)
- ☑ **Generate STFT-based Spectrograms** - Create spectrograms from STFT data
- ☑ **Generate STFT-based Chromagrams** - Create chromagrams from STFT data
- ☐ **Reconstruct Audio** - Verify lossless pipeline (creates reconstructed WAV files)

**STFT Parameters:**
- **FFT Size (n_fft)**: 512, 1024, **2048** (default), 4096, 8192
  - Larger = better frequency resolution, worse time resolution
- **Hop Length**: 128, 256, **512** (default), 1024
  - Smaller = more time frames, larger file size
- **Window Type**: **hann** (default), hamming, blackman, bartlett
  - Window function for STFT

### Recommended Settings

**For Music Reconstruction (Gemini AI):**
```
FFT Size: 2048
Hop Length: 512
Window: hann
Enable: STFT Analysis, Spectrograms, Chromagrams, Reconstruction
```

**For High-Resolution Analysis:**
```
FFT Size: 4096
Hop Length: 256
Window: hann
```

**For Fast Processing:**
```
FFT Size: 1024
Hop Length: 512
Window: hann
```

## Using STFT Data with AI Models

The exported STFT data is perfect for AI-based music reconstruction:

### Files to Provide to AI (e.g., Gemini)

For each stem, provide:
1. `[stem]_magnitude.npy` - Amplitude information
2. `[stem]_phase.npy` - Phase information
3. `[stem]_metadata.json` - Reconstruction parameters
4. `[stem]_stft_spectrogram.png` - Visual reference
5. `[stem]_stft_chromagram.png` - Harmonic content
6. `[stem]_stft_spectrum_db.csv` - Decibel data
7. `[stem]_stft_chroma_data.csv` - Chroma features

### Loading STFT Data in Python

```python
import numpy as np
import json

# Load magnitude and phase
magnitude = np.load('vocals_magnitude.npy')
phase = np.load('vocals_phase.npy')

# Load metadata
with open('vocals_metadata.json', 'r') as f:
    metadata = json.load(f)

print(f"Sample Rate: {metadata['sample_rate']} Hz")
print(f"Matrix Shape: {magnitude.shape}")
```

### Reconstructing Audio in Python

```python
import librosa
import soundfile as sf
import numpy as np
import json

# Load data
magnitude = np.load('vocals_magnitude.npy')
phase = np.load('vocals_phase.npy')
with open('vocals_metadata.json', 'r') as f:
    metadata = json.load(f)

# Reconstruct complex spectrogram
S_complex = magnitude * np.exp(1j * phase)

# Perform ISTFT
y_reconstructed = librosa.istft(
    S_complex,
    hop_length=metadata['hop_length'],
    win_length=metadata['win_length'],
    window=metadata['window']
)

# Save audio
sf.write('reconstructed.wav', y_reconstructed, metadata['sample_rate'], subtype='PCM_24')
```

## Technical Details

### Why STFT?

The Short-Time Fourier Transform is the foundation of audio analysis:
- **Lossless**: Perfect reconstruction possible with magnitude + phase
- **Quantitative**: Numerical data suitable for AI/ML
- **Standard**: Used by librosa, TensorFlow, PyTorch
- **Flexible**: All other analyses can derive from STFT data

### Data Format

**Magnitude Matrix** (`float32` numpy array):
- Shape: `[frequency_bins, time_frames]`
- Frequency bins: `n_fft // 2 + 1` (e.g., 1025 for n_fft=2048)
- Time frames: `ceil(audio_length / hop_length)`
- Values: Amplitude at each time-frequency point

**Phase Matrix** (`float32` numpy array):
- Same shape as magnitude
- Values: Phase angle in radians (-π to π)

### File Sizes

Approximate sizes for a 3-minute song (44.1kHz):
- Magnitude: ~40 MB (n_fft=2048, hop=512)
- Phase: ~40 MB
- Total per stem: ~80 MB
- For 4 stems: ~320 MB

## Comparison: Original vs STFT Methods

| Feature | Original Method | STFT Method |
|---------|----------------|-------------|
| **Spectrogram** | Mel-scale, recalculates STFT | Linear scale, uses saved STFT |
| **Chromagram** | CQT-based, independent STFT | STFT-based, consistent data |
| **Data Export** | CSV only (dB values) | NPY (magnitude/phase) + CSV |
| **Reconstruction** | Not possible | Perfect reconstruction |
| **AI/ML Ready** | Limited | Full quantitative data |
| **Consistency** | Each analysis independent | All from same STFT |

**Both methods are available!** You can use original methods for quick visualization and STFT methods for quantitative analysis.

## Troubleshooting

**Large file sizes:**
- Reduce `n_fft` (e.g., 1024 instead of 2048)
- Increase `hop_length` (e.g., 1024 instead of 512)
- Disable reconstruction if not needed

**Memory errors:**
- Process one file at a time
- Close other applications
- Use smaller STFT parameters

**Reconstruction doesn't match original:**
- This is expected! STFT has edge effects
- Quality depends on window overlap
- Use `hop_length = n_fft // 4` for best results

## Credits

STFT implementation uses:
- **librosa** - Audio analysis library
- **numpy** - Matrix operations
- **soundfile** - High-fidelity audio I/O

Developed for TeXmExDeX's Quantitative Audio Lab
