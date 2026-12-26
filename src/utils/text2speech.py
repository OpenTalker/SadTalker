import os
import tempfile


def first_model(api):
    models = getattr(api, "models", None)
    if models is None:
        models = api.list_models()
        if hasattr(models, "list_tts_models"):
            models = models.list_tts_models()
        elif hasattr(models, "list_models"):
            models = models.list_models()
    if not models:
        raise ValueError("No Coqui TTS models available")
    return models[0]


class TTSTalker:
    def __init__(self):
        self.tts = None

    def test(self, text, language="en", reference_audio=None):
        if not text or not text.strip():
            raise ValueError("Enter text to generate speech")
        if self.tts is None:
            # Keep the uploaded-audio workflow independent of Coqui initialization.
            from TTS.api import TTS
            self.tts = TTS(first_model(TTS()))

        options = {}
        if self.tts.is_multi_lingual:
            options["language"] = language
        if reference_audio:
            if not self.tts.is_multi_speaker:
                raise ValueError("The selected model does not support reference voices")
            options["speaker_wav"] = reference_audio
        elif self.tts.is_multi_speaker:
            speakers = self.tts.speakers
            if not speakers:
                raise ValueError("This model needs a reference recording")
            options["speaker"] = speakers[0]

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            path = tmp.name
        try:
            self.tts.tts_to_file(text, file_path=path, **options)
        except Exception:
            if os.path.exists(path):
                os.unlink(path)
            raise
        return path
