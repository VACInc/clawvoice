# Local speech synthesis

This wrapper uses [Breeze TTS 2](https://huggingface.co/BreezeBlue/Breeze-TTS-2). Check the upstream non-commercial license before use. Supply the upstream runtime on PYTHONPATH, point BREEZE_WEIGHTS to the downloaded model and run server.py on a private host. Only the HTTP speech API on port 5051 is needed. The sample uses a text description and contains no reference recordings.

Set BREEZE_VOICES to a catalog path or use voices/voices.json. Generated voices take an instruction. For new reference clips, use a four to ten second mono PCM16 WAV at 24 kHz, the matching transcript, source and owner. Human references require permission, consent_by and consent_date. Run calibrate.py with the voice names to measure levels. The optional small_speaker profile has its own gain, presence_db and makeup.

The optional reload endpoint requires a loopback request with a bearer credential. When using systemd, use a private RuntimeDirectory with mode 0700. The process writes a temporary credential to reload inside that directory. Without a runtime directory the reload endpoint remains disabled. Keep access to the speech API private.
