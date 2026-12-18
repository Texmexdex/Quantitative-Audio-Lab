import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys
import json
from pathlib import Path
from PIL import Image, ImageTk
import pygame
import time
from datetime import datetime
from main import AudioAnalyzer

class AudioAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("TeXmExDeX's Quantitative Audio Lab")
        self.root.geometry("1200x800")
        self.root.configure(bg="#1e1e1e")
        
        # Initialize pygame mixer for audio playback
        pygame.mixer.init()
        
        self.analyzer = None
        self.current_files = []
        self.processing = False
        self.current_results = None
        self.current_audio = None
        self.is_playing = False
        self.audio_length = 0
        self.play_start_time = 0
        self.pause_position = 0
        self.updating_slider = False
        
        # Default settings
        self.settings = {
            "quality_preset": "balanced",
            "vocal_model": "mdx_extra",
            "instrument_model": "htdemucs_ft",
            "use_6stems": False,
            "shifts": 1,
            "overlap": 0.25,
            "segment_length": 8,
            "use_int24": True,
            "two_pass": True,
            "save_stems": True,
            "generate_spectrograms": True,
            "generate_chromagrams": True,
            "analyze_chords": True,
            "analyze_pitch": True,
            "show_console": True
        }
        
        # Setup logging
        self.log_file = "debug_log.txt"
        self.setup_logging()
        
        # Load saved settings
        self.load_settings()
        
        self.setup_ui()
        self.log("Application started")
    
    def setup_logging(self):
        """Redirect stdout and stderr to log file and capture"""
        self.log_buffer = []
        
        class LogCapture:
            def __init__(self, log_func, original_stream):
                self.log_func = log_func
                self.original_stream = original_stream
            
            def write(self, text):
                if text.strip():
                    self.log_func(text.strip())
                if self.original_stream:
                    self.original_stream.write(text)
            
            def flush(self):
                if self.original_stream:
                    self.original_stream.flush()
        
        # Keep original streams
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        
        # Redirect to log capture
        sys.stdout = LogCapture(self.log, self.original_stdout)
        sys.stderr = LogCapture(lambda x: self.log(f"ERROR: {x}"), self.original_stderr)
    
    def log(self, message):
        """Log message to file and buffer"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        
        # Add to buffer
        self.log_buffer.append(log_entry)
        if len(self.log_buffer) > 1000:  # Keep last 1000 entries
            self.log_buffer.pop(0)
        
        # Write to file
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(log_entry + "\n")
        except OSError as e:
            # Say once that the on-disk debug log is not being written
            if not getattr(self, "_log_file_warned", False):
                self._log_file_warned = True
                warn = (f"WARNING: debug log file {self.log_file} cannot be written ({e}); "
                        f"log entries are only kept in this window. Check the folder exists and is writable.")
                self.log_buffer.append(warn)
                print(warn, file=sys.stderr)
    
    def setup_ui(self):
        # Main container
        main_frame = tk.Frame(self.root, bg="#1e1e1e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top section - File loading
        self.setup_file_section(main_frame)
        
        # Progress section
        self.setup_progress_section(main_frame)
        
        # Middle section - Tabs for different views
        self.setup_tabs_section(main_frame)
        
        # Bottom section - Audio player
        self.setup_player_section(main_frame)
    
    def setup_file_section(self, parent):
        file_frame = tk.Frame(parent, bg="#2d2d2d", relief=tk.RAISED, bd=2)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        title = tk.Label(file_frame, text="TeXmExDeX's Quantitative Audio Lab", 
                        font=("Arial", 18, "bold"), bg="#2d2d2d", fg="#ffffff")
        title.pack(pady=10)
        
        btn_frame = tk.Frame(file_frame, bg="#2d2d2d")
        btn_frame.pack(pady=10)
        
        self.load_single_btn = tk.Button(btn_frame, text="Load Single Track", 
                                         command=self.load_single_file,
                                         bg="#0d7377", fg="white", font=("Arial", 11),
                                         padx=20, pady=10, cursor="hand2")
        self.load_single_btn.pack(side=tk.LEFT, padx=5)
        
        self.load_bulk_btn = tk.Button(btn_frame, text="Load Multiple Tracks", 
                                       command=self.load_bulk_files,
                                       bg="#0d7377", fg="white", font=("Arial", 11),
                                       padx=20, pady=10, cursor="hand2")
        self.load_bulk_btn.pack(side=tk.LEFT, padx=5)
        
        self.settings_btn = tk.Button(btn_frame, text="⚙ Settings", 
                                      command=self.open_settings,
                                      bg="#323232", fg="white", font=("Arial", 11),
                                      padx=20, pady=10, cursor="hand2")
        self.settings_btn.pack(side=tk.LEFT, padx=5)
        
        self.debug_btn = tk.Button(btn_frame, text="📋 Debug Log", 
                                   command=self.open_debug_log,
                                   bg="#323232", fg="white", font=("Arial", 11),
                                   padx=20, pady=10, cursor="hand2")
        self.debug_btn.pack(side=tk.LEFT, padx=5)
        
        self.process_btn = tk.Button(btn_frame, text="▶ Process", 
                                     command=self.start_processing,
                                     bg="#14a085", fg="white", font=("Arial", 11, "bold"),
                                     padx=30, pady=10, cursor="hand2", state=tk.DISABLED)
        self.process_btn.pack(side=tk.LEFT, padx=5)
        
        self.open_folder_btn = tk.Button(btn_frame, text="📁 Open Output", 
                                         command=self.open_output_folder,
                                         bg="#323232", fg="white", font=("Arial", 11),
                                         padx=20, pady=10, cursor="hand2", state=tk.DISABLED)
        self.open_folder_btn.pack(side=tk.LEFT, padx=5)
        
        # File list
        self.file_listbox = tk.Listbox(file_frame, bg="#1e1e1e", fg="white", 
                                       font=("Arial", 10), height=4)
        self.file_listbox.pack(fill=tk.X, padx=10, pady=(0, 10))
    
    def setup_progress_section(self, parent):
        progress_frame = tk.Frame(parent, bg="#2d2d2d", relief=tk.RAISED, bd=2)
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(progress_frame, text="Processing Status", 
                font=("Arial", 12, "bold"), bg="#2d2d2d", fg="#ffffff").pack(pady=5)
        
        # Status line with spinner
        status_frame = tk.Frame(progress_frame, bg="#2d2d2d")
        status_frame.pack(pady=5)
        
        self.spinner_label = tk.Label(status_frame, text="", font=("Arial", 12), 
                                      bg="#2d2d2d", fg="#00ff00")
        self.spinner_label.pack(side=tk.LEFT, padx=5)
        
        self.progress_label = tk.Label(status_frame, text="Ready", 
                                       font=("Arial", 10), bg="#2d2d2d", fg="#00ff00")
        self.progress_label.pack(side=tk.LEFT)
        
        # Progress bar - simple and clean
        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate', 
                                           length=400, maximum=100)
        self.progress_bar.pack(pady=5)
        
        # Step indicators
        steps_frame = tk.Frame(progress_frame, bg="#2d2d2d")
        steps_frame.pack(pady=10)
        
        self.step_labels = []
        steps = ["Vocal Sep", "Instrument Sep", "Spectrograms", "Chromagrams", "Chords", "Pitch"]
        for i, step in enumerate(steps):
            label = tk.Label(steps_frame, text=step, bg="#323232", fg="#666666",
                           font=("Arial", 9), padx=10, pady=5, relief=tk.RAISED)
            label.grid(row=0, column=i, padx=2)
            self.step_labels.append(label)
        
        # Spinner animation
        self.spinner_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_index = 0
        self.spinner_active = False
    
    def setup_tabs_section(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Stems tab
        self.stems_tab = tk.Frame(self.notebook, bg="#1e1e1e")
        self.notebook.add(self.stems_tab, text="Stems")
        
        self.stems_listbox = tk.Listbox(self.stems_tab, bg="#2d2d2d", fg="white",
                                        font=("Arial", 11), selectmode=tk.SINGLE)
        self.stems_listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.stems_listbox.bind('<<ListboxSelect>>', self.on_stem_select)
        
        # Visualizations tab with sub-tabs
        self.viz_tab = tk.Frame(self.notebook, bg="#1e1e1e")
        self.notebook.add(self.viz_tab, text="Visualizations")
        
        # Create sub-notebook for different visualization types
        self.viz_notebook = ttk.Notebook(self.viz_tab)
        self.viz_notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Spectrogram sub-tab
        self.spec_frame = tk.Frame(self.viz_notebook, bg="#1e1e1e")
        self.viz_notebook.add(self.spec_frame, text="Spectrograms")
        
        spec_canvas_frame = tk.Frame(self.spec_frame, bg="#1e1e1e")
        spec_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.spec_canvas = tk.Canvas(spec_canvas_frame, bg="#1e1e1e")
        spec_scrollbar_y = tk.Scrollbar(spec_canvas_frame, orient="vertical", command=self.spec_canvas.yview)
        spec_scrollbar_x = tk.Scrollbar(spec_canvas_frame, orient="horizontal", command=self.spec_canvas.xview)
        
        self.spec_canvas.configure(yscrollcommand=spec_scrollbar_y.set, xscrollcommand=spec_scrollbar_x.set)
        
        spec_scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        spec_scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.spec_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Chromagram sub-tab
        self.chroma_frame = tk.Frame(self.viz_notebook, bg="#1e1e1e")
        self.viz_notebook.add(self.chroma_frame, text="Chromagrams")
        
        chroma_canvas_frame = tk.Frame(self.chroma_frame, bg="#1e1e1e")
        chroma_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.chroma_canvas = tk.Canvas(chroma_canvas_frame, bg="#1e1e1e")
        chroma_scrollbar_y = tk.Scrollbar(chroma_canvas_frame, orient="vertical", command=self.chroma_canvas.yview)
        chroma_scrollbar_x = tk.Scrollbar(chroma_canvas_frame, orient="horizontal", command=self.chroma_canvas.xview)
        
        self.chroma_canvas.configure(yscrollcommand=chroma_scrollbar_y.set, xscrollcommand=chroma_scrollbar_x.set)
        
        chroma_scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        chroma_scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.chroma_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Chord Analysis sub-tab
        self.chord_frame = tk.Frame(self.viz_notebook, bg="#1e1e1e")
        self.viz_notebook.add(self.chord_frame, text="Chord Analysis")
        
        self.chord_text = tk.Text(self.chord_frame, bg="#2d2d2d", fg="white",
                                  font=("Courier", 10), wrap=tk.NONE)
        chord_scrollbar_y = tk.Scrollbar(self.chord_frame, command=self.chord_text.yview)
        chord_scrollbar_x = tk.Scrollbar(self.chord_frame, orient="horizontal", command=self.chord_text.xview)
        self.chord_text.config(yscrollcommand=chord_scrollbar_y.set, xscrollcommand=chord_scrollbar_x.set)
        
        chord_scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        chord_scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.chord_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Pitch Analysis sub-tab
        self.pitch_frame = tk.Frame(self.viz_notebook, bg="#1e1e1e")
        self.viz_notebook.add(self.pitch_frame, text="Pitch Analysis")
        
        self.pitch_text = tk.Text(self.pitch_frame, bg="#2d2d2d", fg="white",
                                  font=("Courier", 10), wrap=tk.NONE)
        pitch_scrollbar_y = tk.Scrollbar(self.pitch_frame, command=self.pitch_text.yview)
        pitch_scrollbar_x = tk.Scrollbar(self.pitch_frame, orient="horizontal", command=self.pitch_text.xview)
        self.pitch_text.config(yscrollcommand=pitch_scrollbar_y.set, xscrollcommand=pitch_scrollbar_x.set)
        
        pitch_scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        pitch_scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.pitch_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Analysis tab
        self.analysis_tab = tk.Frame(self.notebook, bg="#1e1e1e")
        self.notebook.add(self.analysis_tab, text="Analysis Data")
        
        self.analysis_text = tk.Text(self.analysis_tab, bg="#2d2d2d", fg="white",
                                     font=("Courier", 10), wrap=tk.WORD)
        self.analysis_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(self.analysis_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.analysis_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.analysis_text.yview)
    
    def setup_player_section(self, parent):
        player_frame = tk.Frame(parent, bg="#2d2d2d", relief=tk.RAISED, bd=2)
        player_frame.pack(fill=tk.X)
        
        tk.Label(player_frame, text="Audio Player", 
                font=("Arial", 12, "bold"), bg="#2d2d2d", fg="#ffffff").pack(pady=5)
        
        # Playback controls
        controls_frame = tk.Frame(player_frame, bg="#2d2d2d")
        controls_frame.pack(pady=5)
        
        self.play_btn = tk.Button(controls_frame, text="▶", command=self.toggle_play,
                                  bg="#14a085", fg="white", font=("Arial", 14, "bold"),
                                  padx=15, pady=5, state=tk.DISABLED)
        self.play_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(controls_frame, text="■", command=self.stop_audio,
                                  bg="#d9534f", fg="white", font=("Arial", 14, "bold"),
                                  padx=15, pady=5, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Time slider
        slider_frame = tk.Frame(player_frame, bg="#2d2d2d")
        slider_frame.pack(fill=tk.X, padx=20, pady=5)
        
        self.time_label = tk.Label(slider_frame, text="0:00", bg="#2d2d2d", fg="white")
        self.time_label.pack(side=tk.LEFT, padx=5)
        
        self.time_slider = tk.Scale(slider_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                    bg="#2d2d2d", fg="white", highlightthickness=0,
                                    command=self.seek_audio, state=tk.DISABLED)
        self.time_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.duration_label = tk.Label(slider_frame, text="0:00", bg="#2d2d2d", fg="white")
        self.duration_label.pack(side=tk.LEFT, padx=5)
        
        # Volume control
        volume_frame = tk.Frame(player_frame, bg="#2d2d2d")
        volume_frame.pack(pady=5)
        
        tk.Label(volume_frame, text="Volume:", bg="#2d2d2d", fg="white").pack(side=tk.LEFT, padx=5)
        self.volume_slider = tk.Scale(volume_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                      bg="#2d2d2d", fg="white", command=self.set_volume)
        self.volume_slider.set(70)
        self.volume_slider.pack(side=tk.LEFT)
        
        # Footer
        footer_frame = tk.Frame(player_frame, bg="#2d2d2d")
        footer_frame.pack(pady=5)
        
        footer_label = tk.Label(footer_frame, text="TeXmExDeX Type Tools © 2025", 
                               font=("Arial", 9), bg="#2d2d2d", fg="#888888")
        footer_label.pack()
    
    def load_single_file(self):
        file = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.m4a *.ogg"), ("All Files", "*.*")]
        )
        if file:
            self.current_files = [file]
            self.update_file_list()
    
    def load_bulk_files(self):
        files = filedialog.askopenfilenames(
            title="Select Audio Files",
            filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.m4a *.ogg"), ("All Files", "*.*")]
        )
        if files:
            self.current_files = list(files)
            self.update_file_list()
    
    def update_file_list(self):
        self.file_listbox.delete(0, tk.END)
        for file in self.current_files:
            self.file_listbox.insert(tk.END, os.path.basename(file))
        self.process_btn.config(state=tk.NORMAL if self.current_files else tk.DISABLED)
    
    def open_settings(self):
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Settings")
        settings_window.geometry("600x750")
        settings_window.configure(bg="#1e1e1e")
        
        # Create scrollable frame
        canvas = tk.Canvas(settings_window, bg="#1e1e1e")
        scrollbar = tk.Scrollbar(settings_window, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#1e1e1e")
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        tk.Label(scrollable_frame, text="Processing Settings", 
                font=("Arial", 14, "bold"), bg="#1e1e1e", fg="white").pack(pady=10)
        
        # Quality Preset
        frame0 = tk.LabelFrame(scrollable_frame, text="Quality Preset", bg="#2d2d2d", fg="white",
                              font=("Arial", 11, "bold"), padx=10, pady=10)
        frame0.pack(fill=tk.X, padx=20, pady=10)
        
        quality_var = tk.StringVar(value=self.settings["quality_preset"])
        
        def update_preset():
            preset = quality_var.get()
            if preset == "fast":
                shifts_var.set(0)
                overlap_var.set(0.25)
                segment_var.set(8)
                two_pass_var.set(False)
            elif preset == "balanced":
                shifts_var.set(1)
                overlap_var.set(0.25)
                segment_var.set(8)
                two_pass_var.set(True)
            elif preset == "high_quality":
                shifts_var.set(5)
                overlap_var.set(0.5)
                segment_var.set(7)
                two_pass_var.set(True)
            elif preset == "maximum":
                shifts_var.set(10)
                overlap_var.set(0.75)
                segment_var.set(7)
                two_pass_var.set(True)
        
        tk.Label(frame0, text="Preset:", bg="#2d2d2d", fg="white").grid(row=0, column=0, sticky=tk.W, pady=5)
        preset_combo = ttk.Combobox(frame0, textvariable=quality_var, width=25,
                    values=["fast", "balanced", "high_quality", "maximum"], state="readonly")
        preset_combo.grid(row=0, column=1, pady=5, padx=5)
        preset_combo.bind("<<ComboboxSelected>>", lambda e: update_preset())
        
        tk.Label(frame0, text="Fast: Quick processing, good quality", 
                bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=1, column=0, columnspan=2, sticky=tk.W)
        tk.Label(frame0, text="Balanced: Recommended for most uses", 
                bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=2, column=0, columnspan=2, sticky=tk.W)
        tk.Label(frame0, text="High Quality: Better results, slower", 
                bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=3, column=0, columnspan=2, sticky=tk.W)
        tk.Label(frame0, text="Maximum: Best quality, very slow", 
                bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=4, column=0, columnspan=2, sticky=tk.W)
        
        # Model selection
        frame1 = tk.LabelFrame(scrollable_frame, text="Models", bg="#2d2d2d", fg="white",
                              font=("Arial", 11, "bold"), padx=10, pady=10)
        frame1.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(frame1, text="Vocal Model:", bg="#2d2d2d", fg="white").grid(row=0, column=0, sticky=tk.W, pady=5)
        vocal_var = tk.StringVar(value=self.settings["vocal_model"])
        ttk.Combobox(frame1, textvariable=vocal_var, width=20,
                    values=["mdx_extra", "mdx_extra_q", "mdx_q"], state="readonly").grid(row=0, column=1, pady=5)
        
        tk.Label(frame1, text="Instrument Model:", bg="#2d2d2d", fg="white").grid(row=1, column=0, sticky=tk.W, pady=5)
        inst_var = tk.StringVar(value=self.settings["instrument_model"])
        ttk.Combobox(frame1, textvariable=inst_var, width=20,
                    values=["htdemucs_ft", "htdemucs", "htdemucs_6s"], state="readonly").grid(row=1, column=1, pady=5)
        
        use_6stems_var = tk.BooleanVar(value=self.settings["use_6stems"])
        tk.Checkbutton(frame1, text="Use 6-stem separation (adds guitar & piano)", 
                      variable=use_6stems_var, bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=5)
        
        # Advanced separation settings
        frame_adv = tk.LabelFrame(scrollable_frame, text="Advanced Separation", bg="#2d2d2d", fg="white",
                              font=("Arial", 11, "bold"), padx=10, pady=10)
        frame_adv.pack(fill=tk.X, padx=20, pady=10)
        
        tk.Label(frame_adv, text="Shifts (quality):", bg="#2d2d2d", fg="white").grid(row=0, column=0, sticky=tk.W, pady=5)
        shifts_var = tk.IntVar(value=self.settings["shifts"])
        tk.Scale(frame_adv, from_=0, to=10, orient=tk.HORIZONTAL, variable=shifts_var,
                bg="#2d2d2d", fg="white", highlightthickness=0).grid(row=0, column=1, pady=5)
        tk.Label(frame_adv, text="0=fast, 10=best", bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=0, column=2, padx=5)
        
        tk.Label(frame_adv, text="Overlap:", bg="#2d2d2d", fg="white").grid(row=1, column=0, sticky=tk.W, pady=5)
        overlap_var = tk.DoubleVar(value=self.settings["overlap"])
        tk.Scale(frame_adv, from_=0.1, to=0.99, resolution=0.05, orient=tk.HORIZONTAL, variable=overlap_var,
                bg="#2d2d2d", fg="white", highlightthickness=0).grid(row=1, column=1, pady=5)
        tk.Label(frame_adv, text="Higher=smoother", bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=1, column=2, padx=5)
        
        tk.Label(frame_adv, text="Segment (seconds):", bg="#2d2d2d", fg="white").grid(row=2, column=0, sticky=tk.W, pady=5)
        segment_var = tk.IntVar(value=int(self.settings["segment_length"]))
        tk.Scale(frame_adv, from_=5, to=20, resolution=1, orient=tk.HORIZONTAL, variable=segment_var,
                bg="#2d2d2d", fg="white", highlightthickness=0).grid(row=2, column=1, pady=5)
        tk.Label(frame_adv, text="Max 7 for htdemucs_ft", bg="#2d2d2d", fg="#888888", font=("Arial", 8)).grid(row=2, column=2, padx=5)
        
        two_pass_var = tk.BooleanVar(value=self.settings["two_pass"])
        tk.Checkbutton(frame_adv, text="Two-pass processing (vocal → instruments)", 
                      variable=two_pass_var, bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=5)
        
        int24_var = tk.BooleanVar(value=self.settings["use_int24"])
        tk.Checkbutton(frame_adv, text="Use 24-bit output (smaller files)", 
                      variable=int24_var, bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").grid(row=4, column=0, columnspan=3, sticky=tk.W, pady=5)
        
        # Analysis options
        frame2 = tk.LabelFrame(scrollable_frame, text="Analysis Options", bg="#2d2d2d", fg="white",
                              font=("Arial", 11, "bold"), padx=10, pady=10)
        frame2.pack(fill=tk.X, padx=20, pady=10)
        
        save_stems_var = tk.BooleanVar(value=self.settings["save_stems"])
        tk.Checkbutton(frame2, text="Save Stems", variable=save_stems_var,
                      bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        spec_var = tk.BooleanVar(value=self.settings["generate_spectrograms"])
        tk.Checkbutton(frame2, text="Generate Spectrograms", variable=spec_var,
                      bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        chroma_var = tk.BooleanVar(value=self.settings["generate_chromagrams"])
        tk.Checkbutton(frame2, text="Generate Chromagrams", variable=chroma_var,
                      bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        chord_var = tk.BooleanVar(value=self.settings["analyze_chords"])
        tk.Checkbutton(frame2, text="Analyze Chords", variable=chord_var,
                      bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        pitch_var = tk.BooleanVar(value=self.settings["analyze_pitch"])
        tk.Checkbutton(frame2, text="Analyze Pitch", variable=pitch_var,
                      bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        # Debug options
        frame3 = tk.LabelFrame(scrollable_frame, text="Debug Options", bg="#2d2d2d", fg="white",
                              font=("Arial", 11, "bold"), padx=10, pady=10)
        frame3.pack(fill=tk.X, padx=20, pady=10)
        
        console_var = tk.BooleanVar(value=self.settings["show_console"])
        tk.Checkbutton(frame3, text="Show Console Window (requires restart)", 
                      variable=console_var, bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").pack(anchor=tk.W, pady=2)
        
        def save_settings():
            self.settings["quality_preset"] = quality_var.get()
            self.settings["vocal_model"] = vocal_var.get()
            self.settings["instrument_model"] = inst_var.get()
            self.settings["use_6stems"] = use_6stems_var.get()
            self.settings["shifts"] = shifts_var.get()
            self.settings["overlap"] = overlap_var.get()
            self.settings["segment_length"] = segment_var.get()
            self.settings["two_pass"] = two_pass_var.get()
            self.settings["use_int24"] = int24_var.get()
            self.settings["save_stems"] = save_stems_var.get()
            self.settings["generate_spectrograms"] = spec_var.get()
            self.settings["generate_chromagrams"] = chroma_var.get()
            self.settings["analyze_chords"] = chord_var.get()
            self.settings["analyze_pitch"] = pitch_var.get()
            self.settings["show_console"] = console_var.get()
            
            # Save settings to file
            self.save_settings()
            settings_window.destroy()
        
        tk.Button(scrollable_frame, text="Save Settings", command=save_settings,
                 bg="#14a085", fg="white", font=("Arial", 11), padx=30, pady=10).pack(pady=20)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def open_debug_log(self):
        """Open debug log viewer window"""
        log_window = tk.Toplevel(self.root)
        log_window.title("Debug Log")
        log_window.geometry("900x600")
        log_window.configure(bg="#1e1e1e")
        
        # Title
        tk.Label(log_window, text="Debug Log Viewer", 
                font=("Arial", 14, "bold"), bg="#1e1e1e", fg="white").pack(pady=10)
        
        # Controls
        controls_frame = tk.Frame(log_window, bg="#2d2d2d")
        controls_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tk.Button(controls_frame, text="Refresh", command=lambda: self.refresh_log(log_text),
                 bg="#0d7377", fg="white", padx=15, pady=5).pack(side=tk.LEFT, padx=5)
        tk.Button(controls_frame, text="Clear Log", command=lambda: self.clear_log(log_text),
                 bg="#d9534f", fg="white", padx=15, pady=5).pack(side=tk.LEFT, padx=5)
        tk.Button(controls_frame, text="Save Log", command=self.save_log_copy,
                 bg="#14a085", fg="white", padx=15, pady=5).pack(side=tk.LEFT, padx=5)
        tk.Button(controls_frame, text="Open Log File", command=self.open_log_file,
                 bg="#323232", fg="white", padx=15, pady=5).pack(side=tk.LEFT, padx=5)
        
        # Log text area
        log_frame = tk.Frame(log_window, bg="#1e1e1e")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        log_text = tk.Text(log_frame, bg="#1a1a1a", fg="#00ff00",
                          font=("Courier", 9), wrap=tk.WORD)
        log_scrollbar = tk.Scrollbar(log_frame, command=log_text.yview)
        log_text.config(yscrollcommand=log_scrollbar.set)
        
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Load log content
        self.refresh_log(log_text)
        
        # Auto-scroll to bottom
        log_text.see(tk.END)
    
    def refresh_log(self, text_widget):
        """Refresh log display"""
        text_widget.delete(1.0, tk.END)
        for entry in self.log_buffer:
            text_widget.insert(tk.END, entry + "\n")
        text_widget.see(tk.END)
    
    def clear_log(self, text_widget):
        """Clear log buffer and file"""
        if messagebox.askyesno("Clear Log", "Are you sure you want to clear the debug log?"):
            self.log_buffer.clear()
            try:
                with open(self.log_file, "w") as f:
                    f.write("")
                self.log("Log cleared")
            except OSError as e:
                messagebox.showerror("Clear Log", f"The log file {self.log_file} could not be cleared:\n{e}")
            self.refresh_log(text_widget)
    
    def save_log_copy(self):
        """Save a copy of the log file"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            initialfile=f"debug_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        if file_path:
            try:
                with open(self.log_file, "r") as src:
                    with open(file_path, "w") as dst:
                        dst.write(src.read())
                messagebox.showinfo("Success", f"Log saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save log: {str(e)}")
    
    def open_log_file(self):
        """Open log file in default text editor"""
        if os.path.exists(self.log_file):
            os.startfile(self.log_file)
        else:
            messagebox.showinfo("Info", "Log file not found")
    
    def save_settings(self):
        """Save settings to file"""
        try:
            with open("settings.json", "w") as f:
                json.dump(self.settings, f, indent=2)
            self.log("Settings saved")
        except Exception as e:
            self.log(f"Failed to save settings: {str(e)}")
    
    def load_settings(self):
        """Load settings from file"""
        try:
            if os.path.exists("settings.json"):
                with open("settings.json", "r") as f:
                    saved_settings = json.load(f)
                    self.settings.update(saved_settings)
                self.log("Settings loaded")
        except Exception as e:
            self.log(f"Failed to load settings: {str(e)}")
    
    def start_processing(self):
        if self.processing or not self.current_files:
            return
        
        self.processing = True
        self.process_btn.config(state=tk.DISABLED)
        
        # Reset progress
        self.progress_bar['value'] = 0
        
        # Start spinner
        self.spinner_active = True
        self.animate_spinner()
        
        # Reset step indicators
        for label in self.step_labels:
            label.config(bg="#323232", fg="#666666")
        
        # Process in separate thread
        thread = threading.Thread(target=self.process_files)
        thread.daemon = True
        thread.start()
    
    def process_files(self):
        for file in self.current_files:
            self.analyzer = AudioAnalyzer(progress_callback=self.update_progress_callback)
            try:
                self.log(f"Processing file: {file}")
                results = self.analyzer.process_file(file, self.settings)
                self.current_results = results
                self.log(f"Processing completed successfully for: {os.path.basename(file)}")
                self.root.after(0, self.display_results, results)
            except Exception as e:
                import traceback
                error_msg = f"Processing failed: {str(e)}"
                error_trace = traceback.format_exc()
                self.log(f"ERROR: {error_msg}")
                self.log(f"Traceback:\n{error_trace}")
                self.root.after(0, messagebox.showerror, "Error", error_msg)
        
        self.root.after(0, self.processing_complete)
    
    def update_progress_callback(self, step, message):
        self.log(f"Progress: {step} - {message}")
        self.root.after(0, self.update_progress_ui, step, message)
    
    def update_progress_ui(self, step, message):
        self.progress_label.config(text=message)
        
        # Update step indicators and progress bar
        if "/" in step:
            parts = step.split("/")
            current_step = int(parts[0]) - 1
            total_steps = int(parts[1])
            
            # Calculate percentage
            percentage = int((current_step / total_steps) * 100)
            self.progress_bar['value'] = percentage
            
            # Update step indicator
            if 0 <= current_step < len(self.step_labels):
                self.step_labels[current_step].config(bg="#14a085", fg="white")
    
    def processing_complete(self):
        self.processing = False
        self.spinner_active = False
        self.spinner_label.config(text="✓")
        self.progress_bar['value'] = 100
        self.process_btn.config(state=tk.NORMAL)
        self.open_folder_btn.config(state=tk.NORMAL)
        self.progress_label.config(text="Processing Complete!")
        messagebox.showinfo("Success", "Audio analysis complete!")
    
    def animate_spinner(self):
        """Animate the spinner to show activity"""
        if self.spinner_active:
            self.spinner_label.config(text=self.spinner_chars[self.spinner_index])
            self.spinner_index = (self.spinner_index + 1) % len(self.spinner_chars)
            self.root.after(100, self.animate_spinner)
    
    def open_output_folder(self):
        """Open the output folder in file explorer"""
        if self.current_results and self.current_results.get("output_folder"):
            folder = self.current_results["output_folder"]
            if os.path.exists(folder):
                os.startfile(folder)
        else:
            # Open main output directory
            if os.path.exists("output"):
                os.startfile("output")
    
    def display_results(self, results):
        # Update stems list
        self.stems_listbox.delete(0, tk.END)
        for stem_name in results["stems"].keys():
            self.stems_listbox.insert(tk.END, stem_name)
        
        # Display analysis data
        self.analysis_text.delete(1.0, tk.END)
        self.analysis_text.insert(tk.END, f"Analysis Results\n{'='*50}\n\n")
        self.analysis_text.insert(tk.END, f"Input File: {os.path.basename(results['input'])}\n")
        
        if results.get("output_folder"):
            self.analysis_text.insert(tk.END, f"Output Folder: {results['output_folder']}\n\n")
        
        self.analysis_text.insert(tk.END, f"Stems Generated: {len(results['stems'])}\n")
        for stem in results['stems'].keys():
            self.analysis_text.insert(tk.END, f"  - {stem}\n")
        
        if results.get("chords"):
            self.analysis_text.insert(tk.END, f"\nChord Analysis: Available\n")
            self.analysis_text.insert(tk.END, f"  File: {results['chords']}\n")
        
        if results.get("pitch"):
            self.analysis_text.insert(tk.END, f"\nPitch Analysis: {len(results['pitch'])} stems\n")
            for stem, path in results['pitch'].items():
                if path:
                    self.analysis_text.insert(tk.END, f"  - {stem}: {os.path.basename(path)}\n")
        
        self.analysis_text.insert(tk.END, f"\n{'='*50}\n")
        self.analysis_text.insert(tk.END, f"All files saved to:\n{results.get('output_folder', 'output/')}\n")
        
        # Update visualization tabs
        self.display_chord_analysis()
        self.display_pitch_analysis()
        
        # Auto-select first stem to show visualizations
        if results["stems"]:
            self.stems_listbox.selection_set(0)
            first_stem = list(results["stems"].keys())[0]
            self.display_spectrogram(first_stem)
            self.display_chromagram(first_stem)
    
    def on_stem_select(self, event):
        selection = self.stems_listbox.curselection()
        if selection and self.current_results:
            stem_name = self.stems_listbox.get(selection[0])
            stem_path = self.current_results["stems"].get(stem_name)
            if stem_path and os.path.exists(stem_path):
                self.load_audio(stem_path)
                # Update visualizations for selected stem
                self.display_spectrogram(stem_name)
                self.display_chromagram(stem_name)
    
    def load_audio(self, file_path):
        try:
            import librosa
            
            self.log(f"Loading audio: {os.path.basename(file_path)}")
            
            # Get audio duration
            duration = librosa.get_duration(path=file_path)
            self.audio_length = duration
            
            # Load audio
            pygame.mixer.music.load(file_path)
            self.current_audio = file_path
            self.pause_position = 0
            
            # Update UI
            self.play_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.NORMAL)
            self.time_slider.config(state=tk.NORMAL, to=int(duration))
            self.duration_label.config(text=self.format_time(duration))
            self.time_label.config(text="0:00")
            self.time_slider.set(0)
            
            self.log(f"Audio loaded successfully: {duration:.2f}s")
            
            # Start position update loop
            self.update_position()
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            self.log(f"ERROR loading audio: {str(e)}")
            self.log(f"Traceback:\n{error_trace}")
            messagebox.showerror("Error", f"Failed to load audio: {str(e)}")
    
    def toggle_play(self):
        if self.is_playing:
            pygame.mixer.music.pause()
            self.pause_position = self.get_current_position()
            self.play_btn.config(text="▶")
            self.is_playing = False
        else:
            # Start or resume playback
            pygame.mixer.music.play(start=self.pause_position)
            self.play_start_time = time.time() - self.pause_position
            self.play_btn.config(text="⏸")
            self.is_playing = True
    
    def stop_audio(self):
        pygame.mixer.music.stop()
        self.play_btn.config(text="▶")
        self.is_playing = False
        self.pause_position = 0
        self.time_slider.set(0)
        self.time_label.config(text="0:00")
    
    def seek_audio(self, value):
        if self.updating_slider:
            return
        
        # Stop current playback
        was_playing = self.is_playing
        pygame.mixer.music.stop()
        
        # Set new position
        self.pause_position = float(value)
        
        # Restart if was playing
        if was_playing:
            pygame.mixer.music.play(start=self.pause_position)
            self.play_start_time = time.time() - self.pause_position
            self.is_playing = True
        
        self.time_label.config(text=self.format_time(self.pause_position))
    
    def set_volume(self, value):
        pygame.mixer.music.set_volume(int(value) / 100)
    
    def get_current_position(self):
        """Get current playback position in seconds"""
        if self.is_playing:
            return time.time() - self.play_start_time
        return self.pause_position
    
    def update_position(self):
        """Update slider and time label during playback"""
        if self.is_playing and pygame.mixer.music.get_busy():
            current_pos = self.get_current_position()
            
            if current_pos <= self.audio_length:
                self.updating_slider = True
                self.time_slider.set(int(current_pos))
                self.time_label.config(text=self.format_time(current_pos))
                self.updating_slider = False
            else:
                # Song finished
                self.stop_audio()
        
        # Schedule next update
        if self.current_audio:
            self.root.after(100, self.update_position)
    
    def format_time(self, seconds):
        """Format seconds to MM:SS"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
    
    def display_spectrogram(self, stem_name):
        """Display spectrogram for selected stem"""
        if not self.current_results:
            return
        
        img_path = self.current_results["spectrograms"].get(stem_name)
        if img_path and os.path.exists(img_path):
            img = Image.open(img_path)
            photo = ImageTk.PhotoImage(img)
            
            self.spec_canvas.delete("all")
            self.spec_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            self.spec_canvas.image = photo
            self.spec_canvas.config(scrollregion=self.spec_canvas.bbox("all"))
    
    def display_chromagram(self, stem_name):
        """Display chromagram for selected stem"""
        if not self.current_results:
            return
        
        img_path = self.current_results["chromagrams"].get(stem_name)
        if img_path and os.path.exists(img_path):
            img = Image.open(img_path)
            photo = ImageTk.PhotoImage(img)
            
            self.chroma_canvas.delete("all")
            self.chroma_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
            self.chroma_canvas.image = photo
            self.chroma_canvas.config(scrollregion=self.chroma_canvas.bbox("all"))
    
    def display_chord_analysis(self):
        """Display chord analysis data"""
        if not self.current_results:
            return
        
        self.chord_text.delete(1.0, tk.END)
        
        chord_path = self.current_results.get("chords")
        if chord_path and os.path.exists(chord_path):
            with open(chord_path, 'r') as f:
                content = f.read()
            self.chord_text.insert(tk.END, content)
        else:
            self.chord_text.insert(tk.END, "No chord analysis available.")
    
    def display_pitch_analysis(self):
        """Display pitch analysis data for all stems"""
        if not self.current_results:
            return
        
        self.pitch_text.delete(1.0, tk.END)
        
        pitch_data = self.current_results.get("pitch", {})
        if pitch_data:
            for stem_name, pitch_path in pitch_data.items():
                if pitch_path and os.path.exists(pitch_path):
                    self.pitch_text.insert(tk.END, f"{'='*60}\n")
                    self.pitch_text.insert(tk.END, f"Pitch Analysis: {stem_name}\n")
                    self.pitch_text.insert(tk.END, f"{'='*60}\n\n")
                    
                    # Read first 100 lines of CSV
                    with open(pitch_path, 'r') as f:
                        lines = f.readlines()[:100]
                    self.pitch_text.insert(tk.END, ''.join(lines))
                    
                    if len(lines) == 100:
                        self.pitch_text.insert(tk.END, f"\n... (showing first 100 lines, full data in {os.path.basename(pitch_path)})\n\n")
                    else:
                        self.pitch_text.insert(tk.END, "\n\n")
        else:
            self.pitch_text.insert(tk.END, "No pitch analysis available.")

def main():
    root = tk.Tk()
    app = AudioAnalyzerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
