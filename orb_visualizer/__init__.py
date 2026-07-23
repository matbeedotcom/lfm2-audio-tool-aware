"""orb_visualizer — sentient-core web UI for the blip tool-dispatch demo.

Public API:
    start(port=7777) -> str
    emit(state=None, primary=None, secondary=None, icon=None, log=None) -> None
    blip() -> None                                # radial burst
    audio_level(samples_or_rms, source="out")     # live waveform driver
    stop() -> None

Wire-it-in pattern:

    from orb_visualizer import start, emit, blip, audio_level
    url = start()
    emit(state="listening", primary="…", secondary="user")
    for chunk in user_audio_chunks:               # 30 Hz-ish RMS feed
        audio_level(chunk, source="in")
    emit(state="thinking", primary="…")
    blip(); emit(state="tool_call", primary="weather", icon="☀")
    for chunk in assistant_audio_chunks:
        audio_level(chunk, source="out")          # same throttle, different src
"""
from .server import start, emit, blip, audio_level, stop

__all__ = ["start", "emit", "blip", "audio_level", "stop"]
