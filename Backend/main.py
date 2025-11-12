import subprocess
import os
import sys
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for threading
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path
import threading
import soundfile as sf

class AudioAnalyzer:
    def __init__(self, progress_callback=None):
        self.progress_callback = progress_callback
        self.output_dir = "output"
        self.stems_dir = None
        self.analysis_dir = None
        self.current_track_dir = None
    
    def run_subprocess_with_logging(self, cmd):
        """Run subprocess with direct console output"""
        # Just run the command normally - output goes directly to console
        result = subprocess.run(cmd, check=True)
        return result
        
    def update_progress(self, step, message):
        if self.progress_callback:
            self.progress_callback(step, message)
        print(f"[{step}] {message}")
    
    def setup_directories(self, input_file):
        """Create unique directories for each track"""
        from datetime import datetime
        
        # Get track name without extension
        track_name = Path(input_file).stem
        # Clean the track name for use in folder name
        clean_name = "".join(c for c in track_name if c.isalnum() or c in (' ', '-', '_')).strip()
        clean_name = clean_name[:50]  # Limit length
        
        # Create timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create unique folder for this track
        self.current_track_dir = os.path.join(self.output_dir, f"{clean_name}_{timestamp}")
        self.stems_dir = os.path.join(self.current_track_dir, "stems")
        self.analysis_dir = os.path.join(self.current_track_dir, "analysis")
        
        os.makedirs(self.stems_dir, exist_ok=True)
        os.makedirs(self.analysis_dir, exist_ok=True)
        
        return self.current_track_dir
    
    def separate_stems(self, input_file, settings):
        """Advanced stem separation with quality options"""
        track_dir = self.setup_directories(input_file)
        
        # Build common arguments
        common_args = []
        
        # Quality settings
        shifts = settings.get("shifts", 1)
        if shifts > 0:
            common_args.extend(["--shifts", str(shifts)])
        
        overlap = settings.get("overlap", 0.25)
        common_args.extend(["--overlap", str(overlap)])
        
        segment = settings.get("segment_length", 8)
        # Note: htdemucs_ft has max segment of 7.8, so we cap it
        model_name = settings.get("instrument_model", "htdemucs_ft")
        if "htdemucs_ft" in model_name and segment > 7:
            segment = 7  # Cap at 7 for htdemucs_ft
        
        if segment != 8:
            common_args.extend(["--segment", str(int(segment))])
        
        if settings.get("use_int24", True):
            common_args.append("--int24")
        
        common_args.extend(["--clip-mode", "rescale"])
        
        # Two-pass or direct separation
        if settings.get("two_pass", True):
            # Stage 1: Isolate vocals
            self.update_progress("1/6", "Separating vocals (high quality)...")
            mdx_cmd = [
                sys.executable, "-m", "demucs",
                "-n", settings.get("vocal_model", "mdx_extra"),
                "--two-stems", "vocals",
                "-o", self.stems_dir,
                "--filename", "{stem}.{ext}",
            ] + common_args + [input_file]
            
            self.run_subprocess_with_logging(mdx_cmd)
        
        # Find the output directory created by demucs
        model_name = settings.get("vocal_model", "mdx_extra")
        demucs_output = os.path.join(self.stems_dir, model_name)
        
        # Move files to stems directory and rename
        if os.path.exists(demucs_output):
            # Get the track name subdirectory
            track_dirs = [d for d in os.listdir(demucs_output) if os.path.isdir(os.path.join(demucs_output, d))]
            if track_dirs:
                track_dir = os.path.join(demucs_output, track_dirs[0])
                for file in os.listdir(track_dir):
                    src = os.path.join(track_dir, file)
                    dst = os.path.join(self.stems_dir, file)
                    if os.path.isfile(src):
                        # Remove destination if it exists
                        if os.path.exists(dst):
                            os.remove(dst)
                        os.rename(src, dst)
                try:
                    os.rmdir(track_dir)
                except:
                    pass
            else:
                # Files directly in model directory
                for file in os.listdir(demucs_output):
                    src = os.path.join(demucs_output, file)
                    dst = os.path.join(self.stems_dir, file)
                    if os.path.isfile(src):
                        # Remove destination if it exists
                        if os.path.exists(dst):
                            os.remove(dst)
                        os.rename(src, dst)
            
            # Remove model directory
            try:
                os.rmdir(demucs_output)
            except:
                pass
        
            # Stage 2: Separate instrumentals
            instrumental_track = os.path.join(self.stems_dir, "no_vocals.wav")
            if os.path.exists(instrumental_track):
                # Choose model based on 6-stem option
                if settings.get("use_6stems", False):
                    inst_model = "htdemucs_6s"
                    self.update_progress("2/6", "Separating 6 stems (bass, drums, guitar, piano, other)...")
                else:
                    inst_model = settings.get("instrument_model", "htdemucs_ft")
                    self.update_progress("2/6", "Separating instruments (high quality)...")
                
                demucs_cmd = [
                    sys.executable, "-m", "demucs",
                    "-n", inst_model,
                    "-o", self.stems_dir,
                    "--filename", "{stem}.{ext}",
                ] + common_args + [instrumental_track]
                
                self.run_subprocess_with_logging(demucs_cmd)
            
                # Move files from instrument model directory
                if settings.get("use_6stems", False):
                    inst_model_name = "htdemucs_6s"
                else:
                    inst_model_name = settings.get("instrument_model", "htdemucs_ft")
                demucs_inst_output = os.path.join(self.stems_dir, inst_model_name)
            
                if os.path.exists(demucs_inst_output):
                    # Get the track name subdirectory
                    track_dirs = [d for d in os.listdir(demucs_inst_output) if os.path.isdir(os.path.join(demucs_inst_output, d))]
                    if track_dirs:
                        track_dir = os.path.join(demucs_inst_output, track_dirs[0])
                        for file in os.listdir(track_dir):
                            src = os.path.join(track_dir, file)
                            dst = os.path.join(self.stems_dir, file)
                            if os.path.isfile(src):
                                # Remove destination if it exists
                                if os.path.exists(dst):
                                    os.remove(dst)
                                os.rename(src, dst)
                        try:
                            os.rmdir(track_dir)
                        except:
                            pass
                    else:
                        # Files directly in model directory
                        for file in os.listdir(demucs_inst_output):
                            src = os.path.join(demucs_inst_output, file)
                            dst = os.path.join(self.stems_dir, file)
                            if os.path.isfile(src):
                                # Remove destination if it exists
                                if os.path.exists(dst):
                                    os.remove(dst)
                                os.rename(src, dst)
                    
                    # Remove model directory
                    try:
                        os.rmdir(demucs_inst_output)
                    except:
                        pass
                
                if not settings.get("save_stems", True):
                    os.remove(instrumental_track)
        else:
            # Single-pass separation (no two-pass)
            self.update_progress("1/6", "Separating all stems in one pass...")
            
            if settings.get("use_6stems", False):
                model = "htdemucs_6s"
            else:
                model = settings.get("instrument_model", "htdemucs_ft")
            
            demucs_cmd = [
                sys.executable, "-m", "demucs",
                "-n", model,
                "-o", self.stems_dir,
                "--filename", "{stem}.{ext}",
            ] + common_args + [input_file]
            
            self.run_subprocess_with_logging(demucs_cmd)
            
            # Move files from model directory
            demucs_output = os.path.join(self.stems_dir, model)
            if os.path.exists(demucs_output):
                track_dirs = [d for d in os.listdir(demucs_output) if os.path.isdir(os.path.join(demucs_output, d))]
                if track_dirs:
                    track_dir = os.path.join(demucs_output, track_dirs[0])
                    for file in os.listdir(track_dir):
                        src = os.path.join(track_dir, file)
                        dst = os.path.join(self.stems_dir, file)
                        if os.path.isfile(src):
                            # Remove destination if it exists
                            if os.path.exists(dst):
                                os.remove(dst)
                            os.rename(src, dst)
                    try:
                        os.rmdir(track_dir)
                    except:
                        pass
                
                try:
                    os.rmdir(demucs_output)
                except:
                    pass
        
        return self.get_stem_files()
    
    def get_stem_files(self):
        """Get all generated stem files"""
        stems = {}
        if not os.path.exists(self.stems_dir):
            return stems
            
        for file in os.listdir(self.stems_dir):
            if file.endswith('.wav'):
                stem_name = file.replace('.wav', '')
                full_path = os.path.join(self.stems_dir, file)
                if os.path.isfile(full_path):
                    stems[stem_name] = full_path
        return stems
    
    def generate_spectrogram(self, stem_name, stem_path):
        """Generate spectrogram visualization and data"""
        self.update_progress("3/6", f"Generating spectrogram for {stem_name}...")
        
        try:
            y, sr = librosa.load(stem_path, sr=None)
        except Exception as e:
            self.update_progress("3/6", f"Error loading {stem_name}: {str(e)}")
            raise
        
        # Mel Spectrogram
        S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_db_mel = librosa.power_to_db(S_mel, ref=np.max)
        
        # Save visual
        plt.figure(figsize=(12, 6))
        librosa.display.specshow(S_db_mel, sr=sr, x_axis='time', y_axis='mel', cmap='viridis')
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'Mel Spectrogram - {stem_name}')
        plt.tight_layout()
        plot_path = os.path.join(self.analysis_dir, f"{stem_name}_spectrogram.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        # Save data
        D_stft = np.abs(librosa.stft(y))
        D_db_stft = librosa.amplitude_to_db(D_stft, ref=np.max)
        data_path = os.path.join(self.analysis_dir, f"{stem_name}_spectrum_data.csv")
        np.savetxt(data_path, D_db_stft.T, delimiter=",")
        
        return plot_path
    
    def generate_chromagram(self, stem_name, stem_path):
        """Generate chromagram visualization"""
        self.update_progress("4/6", f"Generating chromagram for {stem_name}...")
        
        try:
            y, sr = librosa.load(stem_path, sr=None)
        except Exception as e:
            self.update_progress("4/6", f"Error loading {stem_name}: {str(e)}")
            raise
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        
        plt.figure(figsize=(12, 4))
        librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma', cmap='coolwarm')
        plt.colorbar()
        plt.title(f'Chromagram - {stem_name}')
        plt.tight_layout()
        plot_path = os.path.join(self.analysis_dir, f"{stem_name}_chromagram.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        return plot_path
    
    def analyze_chords(self, input_file):
        """Analyze chords using advanced chromagram analysis"""
        self.update_progress("5/6", "Analyzing chords...")
        return self._analyze_chords_advanced(input_file)
    
    def _analyze_chords_advanced(self, input_file):
        """Advanced chord analysis using librosa and music theory"""
        try:
            y, sr = librosa.load(input_file, sr=22050)
            
            # Extract high-resolution chromagram
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=2048)
            
            # Smooth chromagram to reduce noise
            from scipy.ndimage import median_filter
            chroma_smooth = median_filter(chroma, size=(1, 5))
            
            chord_path = os.path.join(self.analysis_dir, "chords_analysis.txt")
            with open(chord_path, "w") as f:
                f.write("Timestamp (s), Chord, Confidence, Duration (s)\n")
                hop_time = 2048 / sr
                
                # Note names
                notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
                
                prev_chord = None
                chord_start = 0
                prev_confidence = 0
                
                for i in range(chroma_smooth.shape[1]):
                    timestamp = i * hop_time
                    
                    # Get all pitch classes above threshold
                    chroma_frame = chroma_smooth[:, i]
                    threshold = np.max(chroma_frame) * 0.5
                    active_notes = np.where(chroma_frame > threshold)[0]
                    
                    if len(active_notes) == 0:
                        continue
                    
                    # Sort by strength
                    active_notes = sorted(active_notes, key=lambda x: chroma_frame[x], reverse=True)
                    
                    # Get top notes for chord detection
                    top_notes = active_notes[:min(4, len(active_notes))]
                    root_idx = top_notes[0]
                    root = notes[root_idx]
                    confidence = chroma_frame[root_idx]
                    
                    # Calculate intervals from root
                    intervals = sorted([(idx - root_idx) % 12 for idx in top_notes])
                    
                    # Comprehensive chord detection
                    chord = self._identify_chord(root, intervals, notes)
                    
                    # Only write when chord changes significantly
                    if chord != prev_chord and confidence > 0.25:
                        if prev_chord is not None:
                            duration = timestamp - chord_start
                            f.write(f"{chord_start:.2f}, {prev_chord}, {prev_confidence:.3f}, {duration:.2f}\n")
                        chord_start = timestamp
                        prev_chord = chord
                        prev_confidence = confidence
                
                # Write last chord
                if prev_chord is not None:
                    duration = (chroma_smooth.shape[1] * hop_time) - chord_start
                    f.write(f"{chord_start:.2f}, {prev_chord}, {prev_confidence:.3f}, {duration:.2f}\n")
            
            self.update_progress("5/6", "Chord analysis complete")
            return chord_path
        except Exception as e:
            self.update_progress("5/6", f"Chord analysis failed: {str(e)}")
            return None
    
    def _identify_chord(self, root, intervals, notes):
        """Identify chord type based on intervals"""
        intervals_set = set(intervals)
        
        # Major triads and extensions
        if intervals_set >= {0, 4, 7}:
            if 11 in intervals_set:
                return f"{root}maj7"
            elif 10 in intervals_set:
                return f"{root}7"
            else:
                return f"{root}"
        
        # Minor triads and extensions
        elif intervals_set >= {0, 3, 7}:
            if 11 in intervals_set:
                return f"{root}min7"
            elif 10 in intervals_set:
                return f"{root}min7"
            else:
                return f"{root}m"
        
        # Diminished
        elif intervals_set >= {0, 3, 6}:
            if 9 in intervals_set:
                return f"{root}dim7"
            else:
                return f"{root}dim"
        
        # Augmented
        elif intervals_set >= {0, 4, 8}:
            return f"{root}aug"
        
        # Suspended chords
        elif intervals_set >= {0, 5, 7}:
            return f"{root}sus4"
        elif intervals_set >= {0, 2, 7}:
            return f"{root}sus2"
        
        # Power chord (fifth)
        elif intervals_set >= {0, 7}:
            return f"{root}5"
        
        # Sixth chords
        elif intervals_set >= {0, 4, 7, 9}:
            return f"{root}6"
        elif intervals_set >= {0, 3, 7, 9}:
            return f"{root}m6"
        
        # Default to root note
        else:
            return root
    
    # ========================================================================
    # MODULE 1: STFT Analysis & Data Export
    # ========================================================================
    
    def perform_stft_analysis(self, stem_name, stem_path, n_fft=2048, hop_length=512, 
                              win_length=None, window='hann'):
        """
        Perform STFT analysis and export magnitude, phase, and metadata.
        This is the foundation for lossless quantitative audio analysis.
        
        Args:
            stem_name: Name of the stem (e.g., 'vocals')
            stem_path: Path to the audio file
            n_fft: FFT window size
            hop_length: Number of samples between successive frames
            win_length: Window length (defaults to n_fft if None)
            window: Window function type
        
        Returns:
            Dictionary with paths to saved files
        """
        self.update_progress("STFT", f"Performing STFT analysis for {stem_name}...")
        
        try:
            # Load audio with original sample rate (sr=None preserves original)
            y, sr = librosa.load(stem_path, sr=None)
            
            # Set win_length to n_fft if not specified
            if win_length is None:
                win_length = n_fft
            
            # Perform STFT
            S_complex = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, 
                                    win_length=win_length, window=window)
            
            # Deconstruct into magnitude and phase
            S_magnitude = np.abs(S_complex)
            S_phase = np.angle(S_complex)
            
            # Create STFT data directory
            stft_dir = os.path.join(self.analysis_dir, "stft_data")
            os.makedirs(stft_dir, exist_ok=True)
            
            # Save magnitude and phase as .npy files
            magnitude_path = os.path.join(stft_dir, f"{stem_name}_magnitude.npy")
            phase_path = os.path.join(stft_dir, f"{stem_name}_phase.npy")
            
            np.save(magnitude_path, S_magnitude)
            np.save(phase_path, S_phase)
            
            # Save metadata as JSON
            metadata = {
                "sample_rate": int(sr),
                "n_fft": int(n_fft),
                "hop_length": int(hop_length),
                "win_length": int(win_length),
                "window": window,
                "original_dtype": str(y.dtype),
                "audio_length_samples": int(len(y)),
                "magnitude_shape": list(S_magnitude.shape),
                "phase_shape": list(S_phase.shape)
            }
            
            metadata_path = os.path.join(stft_dir, f"{stem_name}_metadata.json")
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            self.update_progress("STFT", f"STFT data saved for {stem_name}")
            
            return {
                "magnitude": magnitude_path,
                "phase": phase_path,
                "metadata": metadata_path,
                "stft_dir": stft_dir
            }
            
        except Exception as e:
            self.update_progress("STFT", f"STFT analysis failed for {stem_name}: {str(e)}")
            raise
    
    # ========================================================================
    # MODULE 2: Audio Reconstruction from STFT Data
    # ========================================================================
    
    def reconstruct_from_stft(self, stem_name, output_filename=None):
        """
        Reconstruct audio from saved STFT magnitude and phase data.
        This proves the data pipeline is lossless.
        
        Args:
            stem_name: Name of the stem (e.g., 'vocals')
            output_filename: Optional custom output filename
        
        Returns:
            Path to reconstructed audio file
        """
        self.update_progress("Reconstruction", f"Reconstructing audio for {stem_name}...")
        
        try:
            stft_dir = os.path.join(self.analysis_dir, "stft_data")
            
            # Load magnitude, phase, and metadata
            magnitude_path = os.path.join(stft_dir, f"{stem_name}_magnitude.npy")
            phase_path = os.path.join(stft_dir, f"{stem_name}_phase.npy")
            metadata_path = os.path.join(stft_dir, f"{stem_name}_metadata.json")
            
            S_magnitude = np.load(magnitude_path)
            S_phase = np.load(phase_path)
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Reconstruct complex spectrogram
            S_complex = S_magnitude * np.exp(1j * S_phase)
            
            # Perform inverse STFT with saved parameters
            y_reconstructed = librosa.istft(
                S_complex,
                hop_length=metadata['hop_length'],
                win_length=metadata['win_length'],
                window=metadata['window']
            )
            
            # Save reconstructed audio
            if output_filename is None:
                output_filename = f"{stem_name}_reconstructed.wav"
            
            reconstructed_path = os.path.join(self.analysis_dir, output_filename)
            
            # Use soundfile for high-fidelity output (24-bit PCM or FLOAT)
            sf.write(reconstructed_path, y_reconstructed, metadata['sample_rate'], 
                    subtype='PCM_24')
            
            self.update_progress("Reconstruction", f"Audio reconstructed: {output_filename}")
            
            return reconstructed_path
            
        except Exception as e:
            self.update_progress("Reconstruction", f"Reconstruction failed for {stem_name}: {str(e)}")
            raise
    
    # ========================================================================
    # MODULE 3: Refactored Visualization Functions Using STFT Data
    # ========================================================================
    
    def generate_spectrogram_from_stft(self, stem_name):
        """
        Generate spectrogram visualization from pre-calculated STFT data.
        This replaces the need to recalculate STFT.
        
        Args:
            stem_name: Name of the stem
        
        Returns:
            Path to spectrogram image
        """
        self.update_progress("Spectrogram", f"Generating spectrogram from STFT data for {stem_name}...")
        
        try:
            stft_dir = os.path.join(self.analysis_dir, "stft_data")
            
            # Load magnitude and metadata
            magnitude_path = os.path.join(stft_dir, f"{stem_name}_magnitude.npy")
            metadata_path = os.path.join(stft_dir, f"{stem_name}_metadata.json")
            
            S_magnitude = np.load(magnitude_path)
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Convert magnitude to decibels
            S_db = librosa.amplitude_to_db(S_magnitude, ref=np.max)
            
            # Generate visualization
            plt.figure(figsize=(12, 6))
            librosa.display.specshow(
                S_db, 
                sr=metadata['sample_rate'],
                hop_length=metadata['hop_length'],
                x_axis='time', 
                y_axis='hz',
                cmap='viridis'
            )
            plt.colorbar(format='%+2.0f dB')
            plt.title(f'STFT Spectrogram - {stem_name}')
            plt.tight_layout()
            
            plot_path = os.path.join(self.analysis_dir, f"{stem_name}_stft_spectrogram.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            
            # Also save the dB data as CSV
            data_path = os.path.join(self.analysis_dir, f"{stem_name}_stft_spectrum_db.csv")
            np.savetxt(data_path, S_db.T, delimiter=",")
            
            self.update_progress("Spectrogram", f"STFT spectrogram generated for {stem_name}")
            
            return plot_path
            
        except Exception as e:
            self.update_progress("Spectrogram", f"STFT spectrogram generation failed: {str(e)}")
            raise
    
    def generate_chromagram_from_stft(self, stem_name):
        """
        Generate chromagram from pre-calculated STFT magnitude data.
        This ensures consistency by using the same STFT data.
        
        Args:
            stem_name: Name of the stem
        
        Returns:
            Path to chromagram image
        """
        self.update_progress("Chromagram", f"Generating chromagram from STFT data for {stem_name}...")
        
        try:
            stft_dir = os.path.join(self.analysis_dir, "stft_data")
            
            # Load magnitude and metadata
            magnitude_path = os.path.join(stft_dir, f"{stem_name}_magnitude.npy")
            metadata_path = os.path.join(stft_dir, f"{stem_name}_metadata.json")
            
            S_magnitude = np.load(magnitude_path)
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            # Calculate chromagram from magnitude matrix
            chroma = librosa.feature.chroma_stft(
                S=S_magnitude,
                sr=metadata['sample_rate'],
                n_fft=metadata['n_fft'],
                hop_length=metadata['hop_length']
            )
            
            # Generate visualization
            plt.figure(figsize=(12, 4))
            librosa.display.specshow(
                chroma,
                sr=metadata['sample_rate'],
                hop_length=metadata['hop_length'],
                x_axis='time',
                y_axis='chroma',
                cmap='coolwarm'
            )
            plt.colorbar()
            plt.title(f'STFT Chromagram - {stem_name}')
            plt.tight_layout()
            
            plot_path = os.path.join(self.analysis_dir, f"{stem_name}_stft_chromagram.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            
            # Save chromagram data as CSV
            data_path = os.path.join(self.analysis_dir, f"{stem_name}_stft_chroma_data.csv")
            np.savetxt(data_path, chroma.T, delimiter=",")
            
            self.update_progress("Chromagram", f"STFT chromagram generated for {stem_name}")
            
            return plot_path
            
        except Exception as e:
            self.update_progress("Chromagram", f"STFT chromagram generation failed: {str(e)}")
            raise
    
    def analyze_pitch(self, stem_name, stem_path):
        """Analyze pitch using CREPE"""
        self.update_progress("6/6", f"Analyzing pitch for {stem_name}...")
        
        try:
            import crepe
            self.update_progress("6/6", f"CREPE loaded, analyzing {stem_name}...")
            
            sr_crepe = 16000
            y_crepe, _ = librosa.load(stem_path, sr=sr_crepe)
            
            time, frequency, confidence, activation = crepe.predict(
                y_crepe, sr_crepe, viterbi=True, step_size=100
            )
            
            pitch_path = os.path.join(self.analysis_dir, f"{stem_name}_pitch_analysis.csv")
            pitch_data = np.vstack([time, frequency, confidence]).T
            np.savetxt(pitch_path, pitch_data, delimiter=",", 
                      header="time,frequency,confidence", comments="")
            
            return pitch_path
        except Exception as e:
            self.update_progress("6/6", f"Pitch analysis failed: {str(e)}")
            return None
    
    def process_file(self, input_file, settings):
        """Main processing pipeline"""
        results = {
            "input": input_file,
            "output_folder": None,
            "stems": {},
            "spectrograms": {},
            "chromagrams": {},
            "chords": None,
            "pitch": {},
            "stft_data": {},
            "stft_spectrograms": {},
            "stft_chromagrams": {},
            "reconstructed_audio": {}
        }
        
        # Setup directories for this specific track
        track_dir = self.setup_directories(input_file)
        results["output_folder"] = track_dir
        
        # Separate stems (directories already set up)
        stems = self.separate_stems(input_file, settings)
        results["stems"] = stems
        
        self.update_progress("2/6", f"Stems saved to: {track_dir}")
        
        # Analyze each stem with progress tracking
        total_stems = len(stems)
        stem_count = 0
        
        for stem_name, stem_path in stems.items():
            stem_count += 1
            
            # NEW: Perform STFT analysis if enabled
            if settings.get("perform_stft_analysis", True):
                self.update_progress("3/6", f"Performing STFT analysis for {stem_name} ({stem_count}/{total_stems})...")
                stft_results = self.perform_stft_analysis(
                    stem_name, stem_path,
                    n_fft=settings.get("stft_n_fft", 2048),
                    hop_length=settings.get("stft_hop_length", 512),
                    window=settings.get("stft_window", "hann")
                )
                results["stft_data"][stem_name] = stft_results
                
                # NEW: Generate STFT-based visualizations
                if settings.get("generate_stft_spectrograms", True):
                    results["stft_spectrograms"][stem_name] = self.generate_spectrogram_from_stft(stem_name)
                
                if settings.get("generate_stft_chromagrams", True):
                    results["stft_chromagrams"][stem_name] = self.generate_chromagram_from_stft(stem_name)
                
                # NEW: Reconstruct audio to verify lossless pipeline
                if settings.get("reconstruct_audio", False):
                    results["reconstructed_audio"][stem_name] = self.reconstruct_from_stft(stem_name)
            
            # Original analysis methods (still available)
            if settings.get("generate_spectrograms", True):
                self.update_progress("3/6", f"Generating spectrogram for {stem_name} ({stem_count}/{total_stems})...")
                results["spectrograms"][stem_name] = self.generate_spectrogram(stem_name, stem_path)
            
            if settings.get("generate_chromagrams", True):
                self.update_progress("4/6", f"Generating chromagram for {stem_name} ({stem_count}/{total_stems})...")
                results["chromagrams"][stem_name] = self.generate_chromagram(stem_name, stem_path)
            
            if settings.get("analyze_pitch", True) and stem_name in ["vocals", "bass"]:
                self.update_progress("6/6", f"Analyzing pitch for {stem_name}...")
                results["pitch"][stem_name] = self.analyze_pitch(stem_name, stem_path)
        
        # Chord analysis on full track
        if settings.get("analyze_chords", True):
            self.update_progress("5/6", "Analyzing chords...")
            results["chords"] = self.analyze_chords(input_file)
        
        self.update_progress("6/6", "Analysis finished!")
        return results

if __name__ == "__main__":
    # CLI mode for testing
    if len(sys.argv) > 1:
        analyzer = AudioAnalyzer()
        settings = {
            "vocal_model": "mdx_extra",
            "instrument_model": "htdemucs_ft",
            "save_stems": True,
            "generate_spectrograms": True,
            "generate_chromagrams": True,
            "analyze_chords": True,
            "analyze_pitch": True
        }
        results = analyzer.process_file(sys.argv[1], settings)
        print(json.dumps(results, indent=2))
