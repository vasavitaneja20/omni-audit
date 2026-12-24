from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import cv2
from PIL import Image

from app.agents import AuditState, visual_auditor_agent
from app.config import Settings
from app.models.schemas import Severity, VisualFinding
from app.services.vision_service import (
	VisionAnalysisResponse,
	VisionInputError,
	VisionResponseError,
	VisionService,
	VisualObservation,
)


def _write_image(path: Path, image_format: str = "PNG", size: tuple[int, int] = (24, 12)) -> None:
	Image.new("RGB", size, color="white").save(path, format=image_format)


def _observation(timestamp: float | None = None) -> dict[str, object]:
	return {
		"category": "privacy",
		"title": "Unmasked personal value",
		"description": "A personal identifier is visible.",
		"severity": "high",
		"visual_evidence": "The account field displays [REDACTED_ID].",
		"location": "Account form",
		"frame_timestamp": timestamp,
	}


def test_valid_image_is_decoded_and_resized_with_aspect_ratio(tmp_path: Path) -> None:
	image_path = tmp_path / "screen.png"
	_write_image(image_path, size=(400, 200))
	service = VisionService(Settings(vision_max_dimension=100))

	frames = service.prepare_asset(image_path)
	with Image.open(BytesIO(frames[0].image_bytes)) as resized:
		assert resized.size == (100, 50)
	assert frames[0].mime_type == "image/png"
	assert frames[0].timestamp is None


@pytest.mark.parametrize(
	"case",
	["missing", "empty", "unsupported", "corrupt", "format_mismatch", "pixel_limit"],
)
def test_invalid_image_inputs_are_rejected(tmp_path: Path, case: str) -> None:
	service = VisionService(Settings(vision_max_pixels=100))
	if case == "missing":
		asset_path = tmp_path / "missing.png"
	elif case == "empty":
		asset_path = tmp_path / "empty.png"
		asset_path.touch()
	elif case == "unsupported":
		asset_path = tmp_path / "screen.gif"
		asset_path.write_bytes(b"GIF89a")
	elif case == "corrupt":
		asset_path = tmp_path / "screen.png"
		asset_path.write_bytes(b"not an image")
	elif case == "format_mismatch":
		asset_path = tmp_path / "screen.jpg"
		_write_image(asset_path, image_format="PNG")
	else:
		asset_path = tmp_path / "large.png"
		_write_image(asset_path, size=(20, 20))

	with pytest.raises(VisionInputError):
		service.prepare_asset(asset_path)


def test_video_frames_are_evenly_sampled_and_capture_is_released(
	tmp_path: Path, monkeypatch
) -> None:
	video_path = tmp_path / "clip.mp4"
	video_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00")
	capture = Mock()
	capture.isOpened.return_value = True
	capture.get.side_effect = lambda prop: {
		cv2.CAP_PROP_FRAME_COUNT: 10,
		cv2.CAP_PROP_FPS: 2.0,
	}.get(prop, 0)
	capture.read.return_value = (True, np.zeros((12, 24, 3), dtype=np.uint8))
	monkeypatch.setattr("app.services.vision_service.cv2.VideoCapture", lambda _path: capture)
	service = VisionService(Settings(vision_max_frames=5))

	frames = service.prepare_asset(video_path)

	assert len(frames) == 5
	assert [frame.timestamp for frame in frames] == [0.0, 1.0, 2.0, 3.5, 4.5]
	assert capture.set.call_args_list[0].args[1] == 0
	assert capture.set.call_args_list[-1].args[1] == 9
	capture.release.assert_called_once()


def test_video_capture_is_released_on_decode_error(tmp_path: Path, monkeypatch) -> None:
	video_path = tmp_path / "broken.mp4"
	video_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00")
	capture = Mock()
	capture.isOpened.return_value = True
	capture.get.side_effect = lambda prop: {
		cv2.CAP_PROP_FRAME_COUNT: 2,
		cv2.CAP_PROP_FPS: 2.0,
	}.get(prop, 0)
	capture.read.return_value = (False, None)
	monkeypatch.setattr("app.services.vision_service.cv2.VideoCapture", lambda _path: capture)

	with pytest.raises(VisionInputError, match="undecodable"):
		VisionService().prepare_asset(video_path)
	capture.release.assert_called_once()


class _FakeVisionClient:
	def __init__(self, response_text: str) -> None:
		self.models = self
		self.response_text = response_text
		self.calls = []

	def generate_content(self, *, model, contents, config):
		self.calls.append((model, contents, config))
		return SimpleNamespace(text=self.response_text)


def test_structured_gemini_response_is_validated_and_redacted(
	tmp_path: Path, monkeypatch
) -> None:
	image_path = tmp_path / "screen.png"
	_write_image(image_path)
	client = _FakeVisionClient(
		json.dumps({"findings": [_observation()]})
	)
	service = VisionService(Settings(gemini_api_key="test", gemini_vision_model="gemini-2.5-flash"), client=client)

	findings = service.analyze_asset(image_path)

	assert len(findings) == 1
	assert findings[0].severity is Severity.high
	assert "[REDACTED_ID]" in findings[0].visual_evidence
	assert client.calls[0][0] == "gemini-2.5-flash"
	assert client.calls[0][2].response_mime_type == "application/json"
	assert client.calls[0][2].temperature <= 0.2


def test_empty_findings_are_success_and_malformed_response_fails(
	tmp_path: Path,
) -> None:
	image_path = tmp_path / "screen.png"
	_write_image(image_path)
	service = VisionService(
		Settings(gemini_api_key="test"),
		client=_FakeVisionClient('{"findings": []}'),
	)
	assert service.analyze_asset(image_path) == []

	malformed = VisionService(
		Settings(gemini_api_key="test"),
		client=_FakeVisionClient('{"findings": [{"severity": "urgent"}]}'),
	)
	with pytest.raises(VisionResponseError):
		malformed.analyze_asset(image_path)


def test_visual_auditor_agent_deduplicates_frames_and_preserves_timestamps() -> None:
	first = VisualObservation(**_observation(1.0))
	second = VisualObservation(**{**_observation(3.5), "visual_evidence": "Same field remains visible."})
	vision_service = Mock()
	vision_service.analyze_asset.return_value = [first, second]
	state: AuditState = {"pdf_path": "policy.pdf", "ui_path": "screen.mp4"}

	update = visual_auditor_agent(state, vision_service=vision_service)

	vision_service.analyze_asset.assert_called_once_with("screen.mp4")
	assert len(update["visual_findings"]) == 1
	finding: VisualFinding = update["visual_findings"][0]
	assert finding.finding_id.startswith("visual-")
	assert finding.frame_timestamp == 1.0
	assert "1.000s, 3.500s" in finding.visual_evidence
	assert "Same field remains visible." in finding.visual_evidence
	assert state == {"pdf_path": "policy.pdf", "ui_path": "screen.mp4"}