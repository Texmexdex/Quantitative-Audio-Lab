# TeXmExDeX's Quantitative Audio Lab - Complete Edition

## 🎵 All-in-One Audio Analysis & AI Music Generation Suite

A professional-grade audio processing application combining stem separation, quantitative STFT analysis, and AI music generation/training capabilities.

---

## 🌟 Features Overview

### Core Audio Processing
- ✅ **High-Quality Stem Separation** (vocals, bass, drums, instruments)
- ✅ **Spectrogram Generation** (Mel-scale and STFT-based)
- ✅ **Chromagram Analysis** (harmonic content visualization)
- ✅ **Chord Detection** (advanced music theory analysis)
- ✅ **Pitch Tracking** (CREPE-based fundamental frequency)

### Quantitative STFT Analysis (NEW!)
- ✅ **Lossless Data Pipeline** (magnitude + phase export)
- ✅ **Perfect Audio Reconstruction** (proves lossless quality)
- ✅ **NumPy Data Export** (.npy format for AI/ML)
- ✅ **Metadata Preservation** (all parameters for reconstruction)
- ✅ **CSV Export** (human-readable data)

### AI Music Generation & Training (NEW!)
- ✅ **Text-to-Music Generation** (MusicGen, Riffusion, Magenta)
- ✅ **Custom Model Training** (train on your music collection)
- ✅ **Genre-Specific Models** (create style-specific generators)
- ✅ **STFT-Based Training** (use quantitative audio data)
- ✅ **Stem-Based Training** (train per-instrument models)

---

## 📚 Documentation

### Quick Start Guides
- **[SETUP.md](SETUP.md)** - Installation and setup
- **[AI_QUICK_START.md](AI_QUICK_START.md)** - Generate your first AI track in 5 minutes

### Feature Guides
- **[STFT_ANALYSIS_GUIDE.md](STFT_ANALYSIS_GUIDE.md)** - Quantitative audio analysis
- **[GEMINI_RECONSTRUCTION_GUIDE.md](GEMINI_RECONSTRUCTION_GUIDE.md)** - Using data with Gemini AI
- **[AI_TRAINING_GUIDE.md](AI_TRAINING_GUIDE.md)** - Complete AI training manual

### Technical Documentation
- **[CHANGES_SUMMARY.md](CHANGES_SUMMARY.md)** - STFT feature changelog
- **[AI_INTEGRATION_SUMMARY.md](AI_INTEGRATION_SUMMARY.md)** - AI features overview

---

## 🚀 Quick Start

### 1. Installation
```bash
# Run setup
setup.bat

# Activate environment
Backend\venv\Scripts\activate

# Optional: Install AI models
pip install audiocraft  # For MusicGen
```

### 2. Basic Usage
```bash
# Launch application
run.bat
```

### 3. First Analysis
1. Click "Load Single Track"
2. Select your audio file
3. Click "Process"
4. View results in tabs

### 4. First AI Generation
1. Go to "AI Training & Generation" tab
2. Install MusicGen
3. Enter prompt: "upbeat electronic music"
4. Click "Generate Music"

---

## 💡 Use Cases

### Music Production
- Separate stems for remixing
- Generate AI backing tracks
- Analyze chord progressions
- Extract pitch for MIDI conversion

### Music Research
- Quantitative audio analysis
- Train custom AI models
- Study spectral characteristics
- Analyze harmonic content

### AI/ML Development
- Export STFT data for training
- Fine-tune music generation models
- Develop custom architectures
- Research music synthesis

### Content Creation
- Generate royalty-free music
- Create variations of existing tracks
- Produce background music
- Develop unique soundscapes

---

## 🎛️ Workflow Examples

### Workflow 1: Remix Production
```
1. Load original track
2. Separate stems (vocals, bass, drums, other)
3. Export stems to DAW
4. Create remix
```

### Workflow 2: AI Music Generation
```
1. Generate music with MusicGen
2. Separate generated track into stems
3. Analyze with STFT
4. Fine-tune and export
```

### Workflow 3: Custom AI Training
```
1. Collect 100+ tracks of target genre
2. Prepare training dataset
3. Train custom model (8-12 hours)
4. Generate music in your style
```

### Workflow 4: Quantitative Analysis
```
1. Process track with STFT analysis
2. Export magnitude/phase data
3. Analyze in Python/MATLAB
4. Reconstruct modified audio
```

### Workflow 5: Gemini AI Reconstruction
```
1. Process track with STFT
2. Export all data files
3. Upload to Gemini AI
4. Get AI-reconstructed version
```

---

## 🖥️ System Requirements

### Minimum
- **OS:** Windows 10/11, Linux, macOS
- **CPU:** Quad-core processor
- **RAM:** 8GB
- **GPU:** Optional (CPU works)
- **Disk:** 20GB free space

### Recommended
- **OS:** Windows 11
- **CPU:** 6+ cores
- **RAM:** 16GB
- **GPU:** NVIDIA RTX 3060 (12GB VRAM)
- **Disk:** 50GB SSD

### Optimal (Your System)
- **GPU:** RTX 3090 Ti ✅
- **RAM:** 32GB+ ✅
- **Disk:** NVMe SSD ✅
- **Result:** Perfect for all features!

---

## 📁 Project Structure

```
project_root/
├── Backend/
│   ├── main.py                    # Core audio analysis
│   ├── gui.py                     # GUI application
│   ├── ai_music_trainer.py        # AI training/generation
│   ├── requirements.txt           # Dependencies
│   └── venv/                      # Virtual environment
├── output/                        # Processed audio output
│   └── [track_name_timestamp]/
│       ├── stems/                 # Separated audio stems
│       └── analysis/
│           ├── stft_data/         # STFT magnitude/phase
│           ├── *_spectrogram.png
│           ├── *_chromagram.png
│           └── chords_analysis.txt
├── generated_music/               # AI-generated tracks
├── training_data/                 # AI training datasets
├── ai_models/                     # Trained AI models
├── setup.bat                      # Installation script
├── run.bat                        # Launch script
└── Documentation/
    ├── AI_QUICK_START.md
    ├── AI_TRAINING_GUIDE.md
    ├── STFT_ANALYSIS_GUIDE.md
    └── ...
```

---

## 🎯 Key Features Explained

### Stem Separation
Uses state-of-the-art Demucs models to separate audio into:
- **Vocals** - singing, speech
- **Bass** - bass guitar, synth bass
- **Drums** - percussion, rhythm
- **Other** - all other instruments

**Quality Options:**
- Fast (1-2 minutes)
- Balanced (3-5 minutes) ⭐ Recommended
- High Quality (10-15 minutes)
- Maximum (20-30 minutes)

### STFT Analysis
Performs Short-Time Fourier Transform and exports:
- **Magnitude Matrix** - amplitude data (.npy)
- **Phase Matrix** - phase data (.npy)
- **Metadata** - reconstruction parameters (.json)
- **Spectrograms** - visual representations (.png)
- **CSV Data** - human-readable format

**Use Cases:**
- AI/ML training data
- Quantitative analysis
- Perfect reconstruction
- Gemini AI integration

### AI Music Generation
Generate music using cutting-edge AI models:

**MusicGen (Meta/Facebook)** ⭐ Recommended
- Text-to-music generation
- 5-120 second tracks
- Fine-tunable on custom data
- High quality output

**Riffusion**
- Stable Diffusion for music
- Spectrogram-based generation
- Unique aesthetic
- Experimental results

**Magenta (Google)**
- MIDI generation
- Melody creation
- Drum patterns
- Multiple specialized models

---

## 🔧 Configuration

### Audio Processing Settings
- **Quality Preset:** Fast, Balanced, High Quality, Maximum
- **Vocal Model:** mdx_extra, mdx_extra_q, mdx_q
- **Instrument Model:** htdemucs_ft, htdemucs, htdemucs_6s
- **Two-Pass Processing:** Separate vocals first, then instruments
- **6-Stem Mode:** Add guitar and piano separation

### STFT Settings
- **FFT Size:** 512, 1024, 2048, 4096, 8192
- **Hop Length:** 128, 256, 512, 1024
- **Window:** Hann, Hamming, Blackman, Bartlett
- **Reconstruction:** Enable to verify lossless pipeline

### AI Generation Settings
- **Model:** MusicGen, Riffusion, Magenta
- **Duration:** 5-120 seconds
- **Quality:** Small, Medium, Large models
- **Custom Models:** Use your trained models

---

## 📊 Output Formats

### Audio Files
- **Stems:** WAV (24-bit PCM)
- **Generated Music:** WAV (24-bit PCM)
- **Reconstructed:** WAV (24-bit PCM)

### Data Files
- **STFT Magnitude:** .npy (NumPy array)
- **STFT Phase:** .npy (NumPy array)
- **Metadata:** .json (JSON format)
- **Spectrograms:** .png (PNG image)
- **Analysis Data:** .csv (CSV format)

### Visualizations
- **Spectrograms:** PNG (1800x900 pixels, 150 DPI)
- **Chromagrams:** PNG (1800x600 pixels, 150 DPI)
- **Chord Analysis:** TXT (timestamped)
- **Pitch Analysis:** CSV (time, frequency, confidence)

---

## 🎓 Learning Resources

### Tutorials
1. **Basic Analysis** - Process your first track
2. **STFT Export** - Export quantitative data
3. **AI Generation** - Generate your first AI track
4. **Custom Training** - Train on your music
5. **Advanced Workflows** - Combine all features

### Example Projects
- **Remix Kit:** Separate stems, generate variations
- **AI Album:** Train model, generate full album
- **Research Dataset:** Export STFT data for analysis
- **Style Transfer:** Train on Style A, generate Style B

---

## 🤝 Integration

### DAW Integration
Export stems and generated music to:
- Ableton Live
- FL Studio
- Logic Pro
- Pro Tools
- Reaper
- Any DAW supporting WAV files

### Python Integration
```python
import numpy as np
import json

# Load STFT data
magnitude = np.load('vocals_magnitude.npy')
phase = np.load('vocals_phase.npy')

with open('vocals_metadata.json', 'r') as f:
    metadata = json.load(f)

# Your analysis code here
```

### AI/ML Integration
- Export STFT data for training
- Use as features for classification
- Train custom architectures
- Research music synthesis

---

## 🐛 Troubleshooting

### Common Issues

**"Out of memory"**
- Close other applications
- Use smaller STFT parameters
- Reduce batch size

**"CUDA not available"**
- Install CUDA toolkit
- Update GPU drivers
- Use CPU mode (slower)

**"Model not found"**
- Click Install in AI tab
- Check internet connection
- Restart application

**"Processing failed"**
- Check file format
- Ensure file isn't corrupted
- Check debug_log.txt

### Getting Help
1. Check relevant guide in Documentation/
2. Review debug_log.txt
3. Check model documentation
4. Verify system requirements

---

## 📈 Performance Tips

### For Faster Processing
- Use GPU acceleration
- Choose "Fast" quality preset
- Process shorter files
- Close other applications

### For Better Quality
- Use "Maximum" quality preset
- Enable two-pass processing
- Use larger STFT parameters
- Process with GPU

### For AI Training
- Use high-quality training data
- Train overnight on GPU
- Use 50+ tracks minimum
- Monitor training progress

---

## 🔐 Privacy & Security

### Local Processing
- ✅ All processing done locally
- ✅ No cloud uploads required
- ✅ Your data stays on your machine
- ✅ No internet required (after setup)

### Data Storage
- ✅ All files saved locally
- ✅ You control all data
- ✅ Easy to backup
- ✅ Easy to delete

---

## 📜 License & Legal

### Software License
- Check main LICENSE file
- Open-source dependencies
- Model-specific licenses

### Generated Music
- Check model license terms
- Some require attribution
- Commercial use may have restrictions
- Personal use generally OK

### Training Data
- Only use music you have rights to
- Respect copyright laws
- Consider licensing for commercial use

---

## 🎉 What's Next?

### Immediate Next Steps
1. ✅ Run setup.bat
2. ✅ Process your first track
3. ✅ Generate AI music
4. ✅ Explore STFT analysis

### Short Term (This Week)
1. ✅ Try all AI models
2. ✅ Experiment with prompts
3. ✅ Export STFT data
4. ✅ Analyze results

### Long Term (This Month)
1. ✅ Collect training data
2. ✅ Train custom model
3. ✅ Integrate with DAW
4. ✅ Develop workflow

---

## 🌟 Credits

### Core Technologies
- **Demucs** - Stem separation (Meta/Facebook)
- **librosa** - Audio analysis
- **MusicGen** - AI generation (Meta/Facebook)
- **Riffusion** - Spectrogram generation
- **Magenta** - MIDI generation (Google)

### Development
- **TeXmExDeX** - Original concept and design
- **Community** - Testing and feedback

---

## 📞 Support

### Documentation
- Check guides in Documentation/
- Review example workflows
- Read model documentation

### Community
- r/MachineLearning
- r/WeAreTheMusicMakers
- AI Music Discord servers

### Technical
- Check debug_log.txt
- Review error messages
- Verify system requirements

---

## 🚀 Get Started Now!

```bash
# 1. Install
setup.bat

# 2. Run
run.bat

# 3. Create!
```

**Welcome to the future of audio analysis and AI music generation!** 🎵🤖

---

**Version:** 2.0 (Complete Edition)  
**Last Updated:** January 2025  
**Platform:** Windows, Linux, macOS  
**Status:** Production Ready ✅
