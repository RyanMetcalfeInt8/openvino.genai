# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import sys

from conftest import SAMPLES_PY_DIR, SAMPLES_CPP_DIR, SAMPLES_C_DIR, SAMPLES_JS_DIR
from test_utils import run_sample


# The random test model can emit characters the Windows console code page cannot encode.
PYTHON_UTF8_ENV = {**os.environ, "PYTHONUTF8": "1"}


@pytest.fixture(scope="session")
def qwen3_asr_model_path():
    # Exported the same way as in test_asr_pipeline.py. Skips the test when the qwen-asr package is missing.
    from utils.asr_utils.qwen3_asr import qwen3_asr_split_model_path

    return qwen3_asr_split_model_path()


class TestAutomaticSpeechRecognition:
    @pytest.mark.automatic_speech_recognition
    @pytest.mark.samples
    @pytest.mark.parametrize("convert_model", ["WhisperTiny"], indirect=True)
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    def test_sample_automatic_speech_recognition(self, convert_model, download_test_content):
        # Run C++ sample
        cpp_sample = SAMPLES_CPP_DIR / "automatic_speech_recognition"
        cpp_command = [cpp_sample, convert_model, download_test_content]
        cpp_result = run_sample(cpp_command)

        # Run Python sample
        py_script = SAMPLES_PY_DIR / "automatic_speech_recognition/automatic_speech_recognition.py"
        py_command = [sys.executable, py_script, convert_model, download_test_content]
        py_result = run_sample(py_command)

        # Run C sample
        c_sample = SAMPLES_C_DIR / "whisper_speech_recognition_c"
        c_command = [c_sample, convert_model, download_test_content]
        c_result = run_sample(c_command)

        # Run JS sample
        js_sample = SAMPLES_JS_DIR / "automatic_speech_recognition/automatic_speech_recognition.js"
        js_command = ["node", js_sample, convert_model, download_test_content]
        js_result = run_sample(js_command)

        # Compare results
        assert py_result.stdout == cpp_result.stdout, "Python and C++ results should match"
        assert py_result.stdout == js_result.stdout, "Python and JS results should match"
        assert py_result.stdout == c_result.stdout, "Python and C results should match"

    # The tiny random model never emits a complete language header, so language detection would fail:
    # the language is forced.
    @pytest.mark.automatic_speech_recognition
    @pytest.mark.qwen3_asr
    @pytest.mark.samples
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    def test_sample_asr_streaming(self, qwen3_asr_model_path, download_test_content):
        cpp_sample = SAMPLES_CPP_DIR / "asr_streaming"
        cpp_result = run_sample([cpp_sample, qwen3_asr_model_path, download_test_content, "CPU", "English"])

        py_script = SAMPLES_PY_DIR / "automatic_speech_recognition/asr_streaming.py"
        py_result = run_sample(
            [sys.executable, py_script, qwen3_asr_model_path, download_test_content, "CPU", "English"],
            env=PYTHON_UTF8_ENV,
        )

        assert py_result.stdout == cpp_result.stdout, "Python and C++ results should match"

    @pytest.mark.automatic_speech_recognition
    @pytest.mark.qwen3_asr
    @pytest.mark.samples
    @pytest.mark.parametrize("download_test_content", ["how_are_you_doing_today.wav"], indirect=True)
    def test_sample_asr_streaming_benchmark(self, qwen3_asr_model_path, download_test_content):
        cpp_sample = SAMPLES_CPP_DIR / "asr_streaming_benchmark"
        # The random model never ends its output on its own, so the offline baseline is capped.
        cpp_result = run_sample(
            [
                cpp_sample,
                qwen3_asr_model_path,
                download_test_content,
                *["--language", "English", "--offline-max-new-tokens", "32"],
            ]
        )

        py_script = SAMPLES_PY_DIR / "automatic_speech_recognition/asr_streaming_benchmark.py"
        py_result = run_sample(
            [
                sys.executable,
                py_script,
                qwen3_asr_model_path,
                *["--wav", download_test_content, "--language", "English", "--offline-max-new-tokens", "32"],
            ],
            env=PYTHON_UTF8_ENV,
        )

        for result in (cpp_result, py_result):
            assert "=== Latency: time from end of speech to text ===" in result.stdout
            assert "=== Compute: total inference time ===" in result.stdout
            assert "=== Text ===" in result.stdout
