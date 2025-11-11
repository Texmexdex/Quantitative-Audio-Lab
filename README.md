# AI Audio Analyzer

A professional audio stem separation and analysis tool with a modern GUI interface.

## Features

### Audio Processing
- **Two-Stage Stem Separation**: Isolates vocals, bass, drums, and other instruments using state-of-the-art Demucs models
- **High-Quality Models**: MDX-Net for vocal separation, HTDemucs for instrument separation
- **GPU Acceleration**: Optimized for CUDA 12.1 (RTX 3090 Ti and similar GPUs)

### Analysis Tools
- **Spectrograms**: Visual frequency analysis with exportable data
- **Chromagrams**: Pitch class visualization for harmonic analysis
- **Chord Detection**: Advanced chord recognition (C, Am, G7, Dm7, Fsus4, etc.) using chromagram analysis
- **Pitch Analysis**: Monophonic pitch tracking with CREPE

### GUI Features
- **Single & Bulk Processing**: Load one track or process multiple files
- **Real-Time Progress Tracking**: Visual indicators for each processing step
- **Built-in Audio Player**: Play and preview stems with volume control
- **Interactive Visualizations**: View spectrograms and chromagrams
- **Customizable Settings**: Choose models, toggle analysis features
- **Clean Interface**: Modern dark theme with intuitive controls

## Installation

### Requirements
- Windows 10/11
- Python 3.8 or higher
- NVIDIA GPU with CUDA 12.1 (optional, but recommended for speed)
- 8GB+ RAM (16GB recommended)

### Setup Steps

1. **Run Setup**
   ```
   setup.bat
   ```
   This will:
   - Create a virtual environment
   - Install PyTorch with CUDA support
   - Install all dependencies (Demucs, librosa, essentia, etc.)

2. **Launch Application**
   ```
   run.bat
   ```

## Usage

### Basic Workflow

1. **Load Audio Files**
   - Click "Load Single Track" for one file
   - Click "Load Multiple Tracks" for batch processing
   - Supported formats: MP3, WAV, FLAC, M4A, OGG

2. **Configure Settings** (Optional)
   - Click the ⚙ Settings button
   - Choose separation models
   - Toggle analysis features
   - Enable/disable stem saving

3. **Process**
   - Click "▶ Process" to start
   - Watch the progress indicators
   - Processing time varies by file length and hardware

4. **Explore Results**
   - **Stems Tab**: View and select separated audio stems
   - **Visualizations Tab**: View spectrograms and chromagrams
   - **Analysis Data Tab**: Read chord and pitch analysis results
   - **Audio Player**: Play any stem with playback controls

### Settings Explained

**Quality Presets**
- **Fast**: Quick processing with good quality (shifts=0, overlap=0.25)
- **Balanced**: Recommended for most uses (shifts=1, overlap=0.25) - Default
- **High Quality**: Better results, slower (shifts=5, overlap=0.5, longer segments)
- **Maximum**: Best possible quality, very slow (shifts=10, overlap=0.75, longest segments)

**Models**
- `mdx_extra`: Highest quality vocal separation (recommended)
- `mdx_extra_q`: Quantized high quality (faster)
- `htdemucs_ft`: Fine-tuned 4-stem separation (recommended)
- `htdemucs_6s`: 6-stem separation (adds guitar and piano)

**Advanced Separation**
- **Shifts**: Number of random shifts for averaging (0-10). Higher = better quality but slower
- **Overlap**: Segment overlap ratio (0.1-0.99). Higher = smoother transitions
- **Segment Length**: Processing segment size in seconds (5-20). Longer = better quality, more memory
- **Two-Pass**: First separate vocals, then separate instruments from the instrumental track
- **6-Stem Mode**: Separate into vocals, drums, bass, other, guitar, and piano

**Analysis Options**
- **Save Stems**: Keep separated audio files
- **Generate Spectrograms**: Create frequency visualizations
- **Generate Chromagrams**: Create pitch class visualizations
- **Analyze Chords**: Detect chords throughout the track
- **Analyze Pitch**: Track pitch for vocals and bass

## Output Structure

Each processed track gets its own timestamped folder:

```
output/
├── TrackName_20251111_143022/
│   ├── stems/
│   │   ├── vocals.wav
│   │   ├── bass.wav
│   │   ├── drums.wav
│   │   └── other.wav
│   │
│   └── analysis/
│       ├── vocals_spectrogram.png
│       ├── vocals_spectrum_data.csv
│       ├── vocals_chromagram.png
│       ├── vocals_pitch_analysis.csv
│       ├── bass_spectrogram.png
│       ├── bass_chromagram.png
│       ├── bass_pitch_analysis.csv
│       ├── drums_spectrogram.png
│       ├── other_spectrogram.png
│       └── chords_analysis.txt
│
└── AnotherTrack_20251111_143530/
    ├── stems/
    └── analysis/
```

This structure ensures:
- No file conflicts when processing multiple tracks
- Easy organization and comparison
- Batch processing support
- Clear timestamps for each run

## Troubleshooting

**"Virtual environment not found"**
- Run `setup.bat` first

**CUDA errors**
- Ensure NVIDIA drivers are up to date
- The installer will fall back to CPU if CUDA fails

**Out of memory errors**
- Close other applications
- Process shorter audio files
- Use CPU mode (slower but uses less VRAM)

**Audio playback issues**
- Ensure audio drivers are installed
- Check Windows audio settings

## Technical Details

### Dependencies
- **PyTorch**: Deep learning framework
- **Demucs**: State-of-the-art source separation
- **librosa**: Audio analysis and feature extraction
- **CREPE**: Pitch tracking neural network
- **pygame**: Audio playback
- **tkinter**: GUI framework
- **pychord**: Music theory utilities

### Performance
- GPU processing: ~2-5 minutes per 4-minute song
- CPU processing: ~10-30 minutes per 4-minute song
- Memory usage: 4-8GB RAM, 6-10GB VRAM (GPU mode)

## Credits

Built with:
- [Demucs](https://github.com/facebookresearch/demucs) by Meta Research
- [librosa](https://librosa.org/) for audio analysis
- [Essentia](https://essentia.upf.edu/) for music analysis
- [CREPE](https://github.com/marl/crepe) for pitch tracking

## License

This tool is for personal and educational use. Please respect the licenses of the underlying libraries.
