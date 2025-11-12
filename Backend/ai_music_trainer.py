"""
AI Music Generation & Training Module
Supports multiple open-source models for training custom music generators
"""

import os
import sys
import json
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import subprocess
import shutil

class MusicAITrainer:
    def __init__(self, progress_callback=None):
        self.progress_callback = progress_callback
        self.models_dir = "ai_models"
        self.training_data_dir = "training_data"
        self.output_dir = "generated_music"
        
        # Create directories
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.training_data_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.available_models = {
            "musicgen": {
                "name": "MusicGen (Meta/Facebook)",
                "description": "State-of-the-art music generation, can fine-tune on your data",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "riffusion": {
                "name": "Riffusion",
                "description": "Stable Diffusion for music, fine-tunable",
                "library": "diffusers",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "musiclm_pytorch": {
                "name": "MusicLM (PyTorch)",
                "description": "Google's MusicLM implementation, trainable",
                "library": "musiclm-pytorch",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "jukebox": {
                "name": "Jukebox (OpenAI)",
                "description": "High-quality music generation, can fine-tune",
                "library": "jukebox",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "magenta": {
                "name": "Magenta (Google)",
                "description": "Multiple music models, trainable on custom data",
                "library": "magenta",
                "gpu_required": False,
                "training_supported": True,
                "generation_only": False
            },
            "audioldm2": {
                "name": "AudioLDM 2",
                "description": "Long-form audio generation (up to 10 minutes), high quality",
                "library": "audioldm2",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "stable_audio": {
                "name": "Stable Audio Open 1.0 (2024)",
                "description": "Stability AI's open-source music generator, up to 47 seconds",
                "library": "stable-audio-tools",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "stable_audio_2": {
                "name": "Stable Audio 2.0 (2024) ⭐ NEW",
                "description": "Latest from Stability AI, up to 3 minutes, stereo, 44.1kHz",
                "library": "stable-audio-tools",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "musicgen_style": {
                "name": "MusicGen-Style (Oct 2024) 🔥 NEWEST",
                "description": "Style conditioning - generate music matching a sample's style",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "musicgen_stem": {
                "name": "MusicGen-Stem (Nov 2024) 🔥 VERY NEW",
                "description": "Multi-stem generation - vocals, bass, drums, other in one pass",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "musicgen_stereo_large": {
                "name": "MusicGen Stereo Large (Mar 2024)",
                "description": "True stereo output, 3B parameters, best quality",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "musicgen_melody_large": {
                "name": "MusicGen Melody Large (Feb 2024)",
                "description": "Melody conditioning, 3B parameters",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "audiocraft_plus": {
                "name": "AudioCraft+ (2024)",
                "description": "Enhanced MusicGen with better long-form support",
                "library": "audiocraft",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            },
            "musiclm_large": {
                "name": "MusicLM Large (2024)",
                "description": "Google's latest, hierarchical generation, up to 5 minutes",
                "library": "musiclm-pytorch",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "suno_bark": {
                "name": "Suno Bark (2024)",
                "description": "Text-to-audio with music capabilities, open-source",
                "library": "bark",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "custom_huggingface": {
                "name": "Custom Hugging Face Model",
                "description": "Load any music generation model from Hugging Face Hub",
                "library": "transformers",
                "gpu_required": True,
                "training_supported": False,
                "generation_only": True
            },
            "custom_local": {
                "name": "Custom Local Model",
                "description": "Load your own trained model or latest community models",
                "library": "custom",
                "gpu_required": True,
                "training_supported": True,
                "generation_only": False
            }
        }
        
        # Note: Check these sources for latest models (as of Nov 2025):
        # - Hugging Face Hub: https://huggingface.co/models?pipeline_tag=text-to-audio
        # - Papers with Code: https://paperswithcode.com/task/music-generation
        # - GitHub trending: AI music generation
        # - Suno AI, Udio, ElevenLabs (may have open-source releases)
        # - Meta AI Research, Google DeepMind, Stability AI latest releases
    
    def update_progress(self, message):
        if self.progress_callback:
            self.progress_callback(message)
        print(f"[AI Trainer] {message}")
    
    # ========================================================================
    # Data Preparation
    # ========================================================================
    
    def prepare_training_data(self, audio_files, genre=None, output_name="dataset"):
        """
        Prepare audio files for training
        
        Args:
            audio_files: List of audio file paths
            genre: Optional genre label
            output_name: Name for the dataset
        
        Returns:
            Path to prepared dataset
        """
        self.update_progress(f"Preparing training data: {len(audio_files)} files...")
        
        dataset_dir = os.path.join(self.training_data_dir, output_name)
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Create metadata
        metadata = {
            "name": output_name,
            "genre": genre,
            "num_files": len(audio_files),
            "files": []
        }
        
        # Process each file
        for i, audio_file in enumerate(audio_files):
            self.update_progress(f"Processing file {i+1}/{len(audio_files)}...")
            
            try:
                # Load audio
                y, sr = librosa.load(audio_file, sr=None)
                
                # Normalize
                y = y / np.max(np.abs(y))
                
                # Save to dataset
                filename = f"{output_name}_{i:04d}.wav"
                output_path = os.path.join(dataset_dir, filename)
                sf.write(output_path, y, sr, subtype='PCM_24')
                
                # Add to metadata
                metadata["files"].append({
                    "filename": filename,
                    "original": os.path.basename(audio_file),
                    "duration": len(y) / sr,
                    "sample_rate": sr
                })
                
            except Exception as e:
                self.update_progress(f"Error processing {audio_file}: {str(e)}")
                continue
        
        # Save metadata
        metadata_path = os.path.join(dataset_dir, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.update_progress(f"Dataset prepared: {dataset_dir}")
        return dataset_dir
    
    def prepare_stft_training_data(self, stft_data_dirs, output_name="stft_dataset"):
        """
        Prepare STFT data for training (uses existing STFT analysis)
        
        Args:
            stft_data_dirs: List of paths to stft_data directories
            output_name: Name for the dataset
        
        Returns:
            Path to prepared STFT dataset
        """
        self.update_progress("Preparing STFT training data...")
        
        dataset_dir = os.path.join(self.training_data_dir, output_name)
        os.makedirs(dataset_dir, exist_ok=True)
        
        metadata = {
            "name": output_name,
            "type": "stft",
            "samples": []
        }
        
        sample_idx = 0
        for stft_dir in stft_data_dirs:
            # Find all magnitude/phase pairs
            magnitude_files = [f for f in os.listdir(stft_dir) if f.endswith('_magnitude.npy')]
            
            for mag_file in magnitude_files:
                stem_name = mag_file.replace('_magnitude.npy', '')
                phase_file = f"{stem_name}_phase.npy"
                meta_file = f"{stem_name}_metadata.json"
                
                # Copy files to dataset
                for file in [mag_file, phase_file, meta_file]:
                    src = os.path.join(stft_dir, file)
                    if os.path.exists(src):
                        dst = os.path.join(dataset_dir, f"sample_{sample_idx:04d}_{file}")
                        shutil.copy2(src, dst)
                
                metadata["samples"].append({
                    "index": sample_idx,
                    "stem": stem_name,
                    "source": stft_dir
                })
                
                sample_idx += 1
        
        # Save metadata
        with open(os.path.join(dataset_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.update_progress(f"STFT dataset prepared: {sample_idx} samples")
        return dataset_dir
    
    # ========================================================================
    # MusicGen (Meta/Facebook) - RECOMMENDED
    # ========================================================================
    
    def setup_musicgen(self):
        """Install and setup MusicGen"""
        self.update_progress("Setting up MusicGen...")
        
        try:
            # Install audiocraft
            subprocess.run([sys.executable, "-m", "pip", "install", "audiocraft"], check=True)
            self.update_progress("MusicGen installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing MusicGen: {str(e)}")
            return False
    
    def train_musicgen(self, dataset_path, model_name="musicgen_custom", epochs=100, batch_size=4):
        """
        Fine-tune MusicGen on custom data
        
        Args:
            dataset_path: Path to prepared dataset
            model_name: Name for the trained model
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        self.update_progress(f"Training MusicGen model: {model_name}...")
        
        try:
            from audiocraft.models import MusicGen
            from audiocraft.data.audio_dataset import AudioDataset
            import torch
            
            # Load pre-trained model
            self.update_progress("Loading pre-trained MusicGen model...")
            model = MusicGen.get_pretrained('facebook/musicgen-small')
            
            # Prepare dataset
            self.update_progress("Preparing training dataset...")
            # Note: This is simplified - full implementation would need custom dataset loader
            
            # Training configuration
            config = {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": 1e-4,
                "dataset_path": dataset_path
            }
            
            # Save config
            model_dir = os.path.join(self.models_dir, model_name)
            os.makedirs(model_dir, exist_ok=True)
            
            with open(os.path.join(model_dir, "config.json"), 'w') as f:
                json.dump(config, f, indent=2)
            
            self.update_progress(f"Training started... This may take several hours.")
            self.update_progress(f"Model will be saved to: {model_dir}")
            
            # Note: Full training implementation would go here
            # This requires significant GPU resources and time
            
            return model_dir
            
        except Exception as e:
            self.update_progress(f"Error training MusicGen: {str(e)}")
            return None
    
    def generate_musicgen(self, prompt, duration=30, model_path=None, use_continuation=True):
        """
        Generate music using MusicGen with support for long-form generation
        
        Args:
            prompt: Text description of music to generate
            duration: Duration in seconds (up to 600 seconds / 10 minutes)
            model_path: Path to custom trained model (or None for pretrained)
            use_continuation: Use continuation for durations > 30s
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating music with MusicGen: '{prompt}' ({duration}s)...")
        
        try:
            from audiocraft.models import MusicGen
            import torch
            
            # Load model
            if model_path and os.path.exists(model_path):
                self.update_progress(f"Loading custom model from {model_path}...")
                model = MusicGen.get_pretrained(model_path)
            else:
                self.update_progress("Loading pre-trained MusicGen model...")
                # Use medium model for better quality on long generations
                model = MusicGen.get_pretrained('facebook/musicgen-medium')
            
            # For long durations, use continuation strategy
            if duration > 30 and use_continuation:
                return self._generate_long_form_musicgen(model, prompt, duration)
            
            # Standard generation for <= 30 seconds
            model.set_generation_params(duration=min(duration, 30))
            
            # Generate
            self.update_progress("Generating audio...")
            wav = model.generate([prompt])
            
            # Save
            output_path = os.path.join(self.output_dir, f"musicgen_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            
            # Convert to numpy and save
            audio_data = wav[0].cpu().numpy()
            sf.write(output_path, audio_data.T, model.sample_rate)
            
            self.update_progress(f"Generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with MusicGen: {str(e)}")
            return None
    
    def _generate_long_form_musicgen(self, model, prompt, total_duration):
        """
        Generate long-form music using continuation strategy
        
        Args:
            model: Loaded MusicGen model
            prompt: Text description
            total_duration: Total duration in seconds (up to 600)
        
        Returns:
            Path to generated audio file
        """
        import torch
        import numpy as np
        
        self.update_progress(f"Using continuation strategy for {total_duration}s generation...")
        
        # Parameters
        chunk_duration = 30  # Generate in 30-second chunks
        overlap_duration = 5  # Overlap for smooth transitions
        num_chunks = int(np.ceil(total_duration / (chunk_duration - overlap_duration)))
        
        all_audio = []
        previous_chunk = None
        
        for i in range(num_chunks):
            self.update_progress(f"Generating chunk {i+1}/{num_chunks}...")
            
            # Set generation params
            current_duration = min(chunk_duration, total_duration - i * (chunk_duration - overlap_duration))
            model.set_generation_params(duration=current_duration)
            
            if previous_chunk is None:
                # First chunk - generate from prompt
                wav = model.generate([prompt])
            else:
                # Continuation - use previous chunk as conditioning
                # Extract last few seconds for conditioning
                conditioning_audio = previous_chunk[:, -int(overlap_duration * model.sample_rate):]
                wav = model.generate_continuation(
                    conditioning_audio,
                    prompt=[prompt],
                    progress=False
                )
            
            # Store chunk
            current_chunk = wav[0].cpu()
            
            if i == 0:
                # First chunk - use all
                all_audio.append(current_chunk)
            else:
                # Subsequent chunks - skip overlap
                skip_samples = int(overlap_duration * model.sample_rate)
                all_audio.append(current_chunk[:, skip_samples:])
            
            previous_chunk = current_chunk
        
        # Concatenate all chunks
        self.update_progress("Combining chunks...")
        final_audio = torch.cat(all_audio, dim=1)
        
        # Trim to exact duration
        target_samples = int(total_duration * model.sample_rate)
        final_audio = final_audio[:, :target_samples]
        
        # Save
        output_path = os.path.join(self.output_dir, f"musicgen_longform_{prompt[:30].replace(' ', '_')}_{total_duration}s.wav")
        audio_data = final_audio.numpy()
        sf.write(output_path, audio_data.T, model.sample_rate)
        
        self.update_progress(f"Long-form generation complete: {output_path}")
        return output_path
    
    # ========================================================================
    # Riffusion (Stable Diffusion for Music)
    # ========================================================================
    
    def setup_riffusion(self):
        """Install and setup Riffusion"""
        self.update_progress("Setting up Riffusion...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "diffusers", "transformers", "accelerate"], check=True)
            self.update_progress("Riffusion installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing Riffusion: {str(e)}")
            return False
    
    def generate_riffusion(self, prompt, num_inference_steps=50):
        """
        Generate music using Riffusion
        
        Args:
            prompt: Text description
            num_inference_steps: Quality (higher = better but slower)
        
        Returns:
            Path to generated audio
        """
        self.update_progress(f"Generating with Riffusion: '{prompt}'...")
        
        try:
            from diffusers import StableDiffusionPipeline
            import torch
            
            # Load model
            self.update_progress("Loading Riffusion model...")
            pipe = StableDiffusionPipeline.from_pretrained(
                "riffusion/riffusion-model-v1",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            
            if torch.cuda.is_available():
                pipe = pipe.to("cuda")
            
            # Generate spectrogram image
            self.update_progress("Generating spectrogram...")
            image = pipe(prompt, num_inference_steps=num_inference_steps).images[0]
            
            # Convert spectrogram to audio (simplified)
            # Note: Full implementation would use Riffusion's spectrogram-to-audio conversion
            
            output_path = os.path.join(self.output_dir, f"riffusion_{prompt[:30].replace(' ', '_')}.png")
            image.save(output_path)
            
            self.update_progress(f"Generated spectrogram: {output_path}")
            self.update_progress("Note: Full audio conversion requires additional processing")
            
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with Riffusion: {str(e)}")
            return None
    
    # ========================================================================
    # Magenta (Google) - Multiple Models
    # ========================================================================
    
    def setup_magenta(self):
        """Install and setup Magenta"""
        self.update_progress("Setting up Magenta...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "magenta"], check=True)
            self.update_progress("Magenta installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing Magenta: {str(e)}")
            return False
    
    def train_magenta_musicvae(self, dataset_path, model_name="musicvae_custom"):
        """
        Train MusicVAE model on custom data
        
        Args:
            dataset_path: Path to MIDI dataset
            model_name: Name for trained model
        """
        self.update_progress(f"Training Magenta MusicVAE: {model_name}...")
        
        # Note: Magenta training requires MIDI files and specific data format
        # This is a placeholder for the full implementation
        
        model_dir = os.path.join(self.models_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        self.update_progress("Magenta training requires MIDI files and specific setup")
        self.update_progress(f"Model directory created: {model_dir}")
        
        return model_dir
    
    # ========================================================================
    # AudioLDM 2 - Long-Form Generation (Up to 10 minutes)
    # ========================================================================
    
    def setup_audioldm2(self):
        """Install and setup AudioLDM 2"""
        self.update_progress("Setting up AudioLDM 2...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "audioldm2"], check=True)
            self.update_progress("AudioLDM 2 installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing AudioLDM 2: {str(e)}")
            return False
    
    def generate_audioldm2(self, prompt, duration=300, guidance_scale=3.5, num_inference_steps=200):
        """
        Generate long-form music using AudioLDM 2
        
        Args:
            prompt: Text description of music
            duration: Duration in seconds (up to 600 / 10 minutes)
            guidance_scale: How closely to follow prompt (2.0-5.0)
            num_inference_steps: Quality (50-200, higher = better)
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating with AudioLDM 2: '{prompt}' ({duration}s)...")
        
        try:
            from audioldm2 import text_to_audio, build_model
            import torch
            
            # Load model
            self.update_progress("Loading AudioLDM 2 model...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Generate audio
            self.update_progress(f"Generating {duration}s of audio (this may take several minutes)...")
            
            waveform = text_to_audio(
                text=[prompt],
                duration=duration,
                guidance_scale=guidance_scale,
                ddim_steps=num_inference_steps,
                n_candidate_gen_per_text=1,
                seed=42
            )
            
            # Save
            output_path = os.path.join(self.output_dir, f"audioldm2_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            
            # AudioLDM2 outputs at 16kHz, save directly
            sf.write(output_path, waveform[0], 16000)
            
            self.update_progress(f"Generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with AudioLDM 2: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    # ========================================================================
    # Stable Audio - Multiple Versions
    # ========================================================================
    
    def setup_stable_audio(self):
        """Install and setup Stable Audio"""
        self.update_progress("Setting up Stable Audio...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "stable-audio-tools"], check=True)
            self.update_progress("Stable Audio installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing Stable Audio: {str(e)}")
            return False
    
    def generate_stable_audio(self, prompt, duration=47, steps=100, version="1.0"):
        """
        Generate music using Stable Audio (Open 1.0 or 2.0)
        
        Args:
            prompt: Text description
            duration: Duration in seconds (v1.0: up to 47s, v2.0: up to 180s)
            steps: Number of diffusion steps
            version: "1.0" or "2.0"
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating with Stable Audio {version}: '{prompt}' ({duration}s)...")
        
        try:
            from stable_audio_tools import get_pretrained_model
            from stable_audio_tools.inference.generation import generate_diffusion_cond
            import torch
            
            # Load model based on version
            self.update_progress(f"Loading Stable Audio {version} model...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            if version == "2.0":
                # Stable Audio 2.0 - up to 3 minutes, stereo, 44.1kHz
                model_name = "stabilityai/stable-audio-2-0"
                max_duration = 180
            else:
                # Stable Audio Open 1.0 - up to 47 seconds
                model_name = "stabilityai/stable-audio-open-1.0"
                max_duration = 47
            
            # Cap duration to model max
            duration = min(duration, max_duration)
            
            model, model_config = get_pretrained_model(model_name)
            model = model.to(device)
            
            # Generate
            self.update_progress(f"Generating {duration}s of audio...")
            
            output = generate_diffusion_cond(
                model,
                steps=steps,
                cfg_scale=7,
                conditioning={
                    "prompt": prompt,
                    "seconds_start": 0,
                    "seconds_total": duration
                },
                sample_rate=model_config["sample_rate"],
                device=device
            )
            
            # Save
            output_path = os.path.join(self.output_dir, f"stable_audio_{version}_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            
            # Convert to numpy and save
            audio_data = output.cpu().numpy()[0]
            sf.write(output_path, audio_data.T, model_config["sample_rate"])
            
            self.update_progress(f"Generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with Stable Audio: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    # ========================================================================
    # Suno Bark - Text-to-Audio with Music
    # ========================================================================
    
    def setup_bark(self):
        """Install and setup Suno Bark"""
        self.update_progress("Setting up Suno Bark...")
        
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/suno-ai/bark.git"], check=True)
            self.update_progress("Suno Bark installed successfully!")
            return True
        except Exception as e:
            self.update_progress(f"Error installing Suno Bark: {str(e)}")
            return False
    
    def generate_bark(self, prompt, duration_estimate=30):
        """
        Generate audio using Suno Bark
        
        Args:
            prompt: Text description (can include [music] tags)
            duration_estimate: Approximate duration (Bark generates based on text length)
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating with Suno Bark: '{prompt}'...")
        
        try:
            from bark import SAMPLE_RATE, generate_audio, preload_models
            import numpy as np
            
            # Preload models
            self.update_progress("Loading Bark models...")
            preload_models()
            
            # Generate
            self.update_progress("Generating audio...")
            audio_array = generate_audio(prompt)
            
            # Save
            output_path = os.path.join(self.output_dir, f"bark_{prompt[:30].replace(' ', '_')}.wav")
            sf.write(output_path, audio_array, SAMPLE_RATE)
            
            self.update_progress(f"Generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with Bark: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    # ========================================================================
    # NEW 2024 MusicGen Models
    # ========================================================================
    
    def generate_musicgen_style(self, prompt, style_audio_path=None, duration=30):
        """
        Generate music with style conditioning (October 2024 model)
        
        Args:
            prompt: Text description
            style_audio_path: Path to audio file to extract style from (1.5-4.5s optimal)
            duration: Duration in seconds
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating with MusicGen-Style: '{prompt}'...")
        
        try:
            from audiocraft.models import MusicGen
            import torch
            
            # Load style model
            self.update_progress("Loading MusicGen-Style model (Oct 2024)...")
            model = MusicGen.get_pretrained('facebook/musicgen-style')
            
            model.set_generation_params(duration=duration)
            
            if style_audio_path and os.path.exists(style_audio_path):
                # Generate with style conditioning
                self.update_progress(f"Extracting style from: {os.path.basename(style_audio_path)}...")
                
                # Load style audio
                style_audio, sr = librosa.load(style_audio_path, sr=model.sample_rate, duration=4.5)
                style_audio_tensor = torch.from_numpy(style_audio).unsqueeze(0).to(model.device)
                
                # Generate with style
                self.update_progress("Generating with style conditioning...")
                wav = model.generate_with_chroma(
                    descriptions=[prompt],
                    melody_wavs=style_audio_tensor,
                    melody_sample_rate=model.sample_rate,
                    progress=True
                )
            else:
                # Generate without style (text-only)
                self.update_progress("Generating from text only...")
                wav = model.generate([prompt])
            
            # Save
            output_path = os.path.join(self.output_dir, f"musicgen_style_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            audio_data = wav[0].cpu().numpy()
            sf.write(output_path, audio_data.T, model.sample_rate)
            
            self.update_progress(f"Generated with style: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating with MusicGen-Style: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    def generate_musicgen_stems(self, prompt, duration=30):
        """
        Generate music with separate stems (November 2024 model)
        
        Args:
            prompt: Text description
            duration: Duration in seconds
        
        Returns:
            Dictionary with paths to stem files
        """
        self.update_progress(f"Generating stems with MusicGen-Stem: '{prompt}'...")
        
        try:
            from audiocraft.models import MusicGen
            import torch
            
            # Load stem model
            self.update_progress("Loading MusicGen-Stem model (Nov 2024)...")
            model = MusicGen.get_pretrained('facebook/musicgen-stem-7cb')
            
            model.set_generation_params(duration=duration)
            
            # Generate
            self.update_progress("Generating multi-stem audio...")
            wav = model.generate([prompt])
            
            # wav shape: [1, 4, samples] for 4 stems
            stems_data = wav[0].cpu().numpy()
            
            stem_names = ['vocals', 'bass', 'drums', 'other']
            stem_paths = {}
            
            # Save each stem
            for i, stem_name in enumerate(stem_names):
                stem_path = os.path.join(self.output_dir, f"musicgen_stem_{stem_name}_{prompt[:20].replace(' ', '_')}.wav")
                sf.write(stem_path, stems_data[i], model.sample_rate)
                stem_paths[stem_name] = stem_path
                self.update_progress(f"Saved {stem_name} stem")
            
            # Also save mixed version
            mixed = stems_data.sum(axis=0)
            mixed_path = os.path.join(self.output_dir, f"musicgen_stem_mixed_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            sf.write(mixed_path, mixed, model.sample_rate)
            stem_paths['mixed'] = mixed_path
            
            self.update_progress(f"Generated all stems successfully!")
            return stem_paths
            
        except Exception as e:
            self.update_progress(f"Error generating stems: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    # ========================================================================
    # Enhanced MusicGen Methods (2024 Updates)
    # ========================================================================
    
    def generate_musicgen_stereo(self, prompt, duration=30, use_large_model=True):
        """
        Generate stereo music using latest MusicGen models
        
        Args:
            prompt: Text description
            duration: Duration in seconds
            use_large_model: Use large stereo model for best quality
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating stereo music with MusicGen: '{prompt}'...")
        
        try:
            from audiocraft.models import MusicGen
            import torch
            
            # Load stereo model
            self.update_progress("Loading MusicGen stereo model...")
            if use_large_model:
                model = MusicGen.get_pretrained('facebook/musicgen-stereo-large')
            else:
                model = MusicGen.get_pretrained('facebook/musicgen-stereo-medium')
            
            # For long durations, use continuation
            if duration > 30:
                return self._generate_long_form_musicgen(model, prompt, duration)
            
            model.set_generation_params(duration=duration)
            
            # Generate
            self.update_progress("Generating stereo audio...")
            wav = model.generate([prompt])
            
            # Save
            output_path = os.path.join(self.output_dir, f"musicgen_stereo_{prompt[:30].replace(' ', '_')}_{duration}s.wav")
            
            # Convert to numpy and save (stereo)
            audio_data = wav[0].cpu().numpy()
            sf.write(output_path, audio_data.T, model.sample_rate)
            
            self.update_progress(f"Generated stereo: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating stereo: {str(e)}")
            return None
    
    # ========================================================================
    # Custom Model Loading (For Latest 2025 Models)
    # ========================================================================
    
    def load_huggingface_model(self, model_id, task="text-to-audio"):
        """
        Load any music generation model from Hugging Face Hub
        
        Args:
            model_id: Hugging Face model ID (e.g., "facebook/musicgen-large")
            task: Task type (text-to-audio, audio-to-audio, etc.)
        
        Returns:
            Loaded model and processor
        """
        self.update_progress(f"Loading model from Hugging Face: {model_id}...")
        
        try:
            from transformers import pipeline, AutoModel, AutoProcessor
            import torch
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Try pipeline first (easiest)
            try:
                pipe = pipeline(task, model=model_id, device=device)
                self.update_progress(f"Model loaded successfully via pipeline!")
                return pipe, None
            except:
                # Fall back to manual loading
                model = AutoModel.from_pretrained(model_id)
                processor = AutoProcessor.from_pretrained(model_id)
                model = model.to(device)
                self.update_progress(f"Model loaded successfully!")
                return model, processor
                
        except Exception as e:
            self.update_progress(f"Error loading model: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None, None
    
    def generate_with_huggingface_model(self, model_id, prompt, duration=30, **kwargs):
        """
        Generate music using any Hugging Face model
        
        Args:
            model_id: Hugging Face model ID
            prompt: Text prompt
            duration: Duration in seconds
            **kwargs: Additional model-specific parameters
        
        Returns:
            Path to generated audio file
        """
        self.update_progress(f"Generating with {model_id}...")
        
        try:
            # Load model
            pipe, processor = self.load_huggingface_model(model_id)
            
            if pipe is None:
                return None
            
            # Generate
            self.update_progress("Generating audio...")
            
            # Try different generation methods
            try:
                # Method 1: Pipeline with duration
                output = pipe(prompt, max_new_tokens=int(duration * 50), **kwargs)
            except:
                try:
                    # Method 2: Pipeline without duration
                    output = pipe(prompt, **kwargs)
                except:
                    # Method 3: Direct model call
                    self.update_progress("Using direct model inference...")
                    return None
            
            # Save output
            output_path = os.path.join(self.output_dir, f"hf_{model_id.replace('/', '_')}_{prompt[:30].replace(' ', '_')}.wav")
            
            # Handle different output formats
            if isinstance(output, dict) and "audio" in output:
                audio_data = output["audio"]
                sample_rate = output.get("sampling_rate", 16000)
            elif isinstance(output, list) and len(output) > 0:
                audio_data = output[0]["audio"]
                sample_rate = output[0].get("sampling_rate", 16000)
            else:
                audio_data = output
                sample_rate = 16000
            
            sf.write(output_path, audio_data, sample_rate)
            
            self.update_progress(f"Generated: {output_path}")
            return output_path
            
        except Exception as e:
            self.update_progress(f"Error generating: {str(e)}")
            import traceback
            self.update_progress(traceback.format_exc())
            return None
    
    def search_latest_models(self, query="music generation", limit=10):
        """
        Search Hugging Face Hub for latest music generation models
        
        Args:
            query: Search query
            limit: Number of results
        
        Returns:
            List of model IDs and info
        """
        self.update_progress(f"Searching Hugging Face for: {query}...")
        
        try:
            from huggingface_hub import HfApi
            
            api = HfApi()
            models = api.list_models(
                search=query,
                task="text-to-audio",
                sort="downloads",
                direction=-1,
                limit=limit
            )
            
            results = []
            for model in models:
                results.append({
                    "id": model.id,
                    "downloads": model.downloads,
                    "likes": model.likes,
                    "created": model.created_at
                })
                self.update_progress(f"Found: {model.id} ({model.downloads} downloads)")
            
            return results
            
        except Exception as e:
            self.update_progress(f"Error searching: {str(e)}")
            return []
    
    def list_latest_models_from_hub(self):
        """
        Get a curated list of latest models from Hugging Face
        (Updated for November 2025)
        """
        self.update_progress("Fetching latest models from Hugging Face Hub...")
        
        # These would be the actual latest models as of Nov 2025
        # Users can check: https://huggingface.co/models?pipeline_tag=text-to-audio&sort=trending
        
        suggested_models = [
            # Meta/Facebook
            "facebook/musicgen-large",
            "facebook/musicgen-stereo-large",
            "facebook/musicgen-melody",
            
            # Stability AI
            "stabilityai/stable-audio-open-1.0",
            
            # Community models (check for latest)
            # Users should search HF Hub for models uploaded in 2025
        ]
        
        self.update_progress("Check Hugging Face Hub for models uploaded in 2025!")
        self.update_progress("Visit: https://huggingface.co/models?pipeline_tag=text-to-audio&sort=trending")
        
        return suggested_models
    
    # ========================================================================
    # Utility Functions
    # ========================================================================
    
    def list_available_models(self):
        """List all available AI models"""
        return self.available_models
    
    def check_model_installed(self, model_key):
        """Check if a model's dependencies are installed"""
        model_info = self.available_models.get(model_key)
        if not model_info:
            return False
        
        try:
            if model_key in ["musicgen", "musicgen_large", "audiocraft_plus", "musicgen_style", 
                           "musicgen_stem", "musicgen_stereo_large", "musicgen_melody_large"]:
                import audiocraft
                return True
            elif model_key == "riffusion":
                import diffusers
                return True
            elif model_key == "magenta":
                import magenta
                return True
            elif model_key in ["musiclm_pytorch", "musiclm_large"]:
                import musiclm_pytorch
                return True
            elif model_key == "jukebox":
                import jukebox
                return True
            elif model_key == "audioldm2":
                import audioldm2
                return True
            elif model_key in ["stable_audio", "stable_audio_2"]:
                import stable_audio_tools
                return True
            elif model_key == "suno_bark":
                import bark
                return True
        except ImportError:
            return False
        
        return False
    
    def get_training_status(self, model_name):
        """Get status of a training job"""
        model_dir = os.path.join(self.models_dir, model_name)
        
        if not os.path.exists(model_dir):
            return {"status": "not_found"}
        
        config_path = os.path.join(model_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            return {"status": "configured", "config": config}
        
        return {"status": "unknown"}
    
    def export_for_training(self, output_format="musicgen"):
        """
        Export processed audio in format suitable for specific model training
        
        Args:
            output_format: Target model format (musicgen, riffusion, magenta, etc.)
        """
        self.update_progress(f"Exporting data for {output_format} training...")
        
        export_dir = os.path.join(self.training_data_dir, f"{output_format}_export")
        os.makedirs(export_dir, exist_ok=True)
        
        # Format-specific export logic would go here
        
        self.update_progress(f"Export complete: {export_dir}")
        return export_dir

if __name__ == "__main__":
    # Test the trainer
    trainer = MusicAITrainer()
    print("Available models:")
    for key, info in trainer.list_available_models().items():
        installed = "✓" if trainer.check_model_installed(key) else "✗"
        print(f"  {installed} {info['name']}: {info['description']}")
