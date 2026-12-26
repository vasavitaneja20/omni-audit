"""Secure, bounded multipart upload staging for a single API request."""

from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata
import uuid

from fastapi import UploadFile

from app.config import Settings, settings
from app.services.document_service import DocumentProcessingError, validate_pdf
from app.services.vision_service import VisionInputError, VisionService


UPLOAD_CHUNK_BYTES = 64 * 1024


class UploadHandlingError(ValueError):
	"""Base upload error safe to map to a public client response."""


class UnsupportedUploadError(UploadHandlingError):
	"""Raised when the filename extension indicates unsupported media."""


class InvalidUploadError(UploadHandlingError):
	"""Raised when upload content is empty or does not match its media type."""


class OversizedUploadError(UploadHandlingError):
	"""Raised when a streamed upload exceeds its configured size limit."""


class UploadStorageError(RuntimeError):
	"""Raised when a temporary upload cannot be written safely."""


@dataclass(frozen=True)
class SavedUpload:
	path: Path
	display_filename: str


def sanitize_display_filename(filename: str | None, fallback: str) -> str:
	"""Reduce an untrusted upload name to a printable basename for attribution."""
	if not filename:
		return fallback
	basename = filename.replace("\\", "/").split("/")[-1]
	basename = unicodedata.normalize("NFKC", basename)
	basename = "".join(
		character for character in basename if unicodedata.category(character) != "Cc"
	)
	basename = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._-")
	return basename or fallback


def _upload_extension(upload: UploadFile, kind: str) -> tuple[str, str]:
	display_filename = sanitize_display_filename(
		upload.filename,
		"policy.pdf" if kind == "policy" else "ui_asset.png",
	)
	extension = Path(display_filename).suffix.lower()
	if kind == "policy":
		if extension != ".pdf":
			raise UnsupportedUploadError("Policy document must use the PDF extension")
	elif kind == "ui":
		if extension not in {".png", ".jpg", ".jpeg", ".mp4"}:
			raise UnsupportedUploadError("UI asset must be PNG, JPG, JPEG, or MP4")
	else:
		raise ValueError("Upload kind must be policy or ui")
	return extension, display_filename

async def save_upload(
	upload: UploadFile,
	directory: str | Path,
	*,
	kind: str,
	config: Settings = settings,
) -> SavedUpload:
	"""Stream an upload to a random tempfile and validate its actual contents."""
	extension, display_filename = _upload_extension(upload, kind)
	max_size = int(
		(config.pdf_max_size_mb if kind == "policy" else config.vision_max_size_mb)
		* 1024
		* 1024
	)
	internal_name = f"{kind}-{uuid.uuid4().hex}{extension}"
	destination = Path(directory) / internal_name
	total_bytes = 0
	try:
		with destination.open("xb") as output_file:
			while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
				total_bytes += len(chunk)
				if total_bytes > max_size:
					raise OversizedUploadError("Uploaded file exceeds its configured size limit")
				output_file.write(chunk)
	except OversizedUploadError:
		destination.unlink(missing_ok=True)
		raise
	except OSError as error:
		destination.unlink(missing_ok=True)
		raise UploadStorageError("Could not stage uploaded file") from error
	except Exception:
		destination.unlink(missing_ok=True)
		raise
	if total_bytes == 0:
		destination.unlink(missing_ok=True)
		raise InvalidUploadError("Uploaded file is empty")

	try:
		if kind == "policy":
			validate_pdf(destination, config)
		else:
			VisionService(config=config).prepare_asset(destination)
	except UnsupportedUploadError:
		destination.unlink(missing_ok=True)
		raise
	except (DocumentProcessingError, VisionInputError) as error:
		destination.unlink(missing_ok=True)
		raise InvalidUploadError("Uploaded content is invalid or does not match its extension") from error
	except Exception:
		destination.unlink(missing_ok=True)
		raise
	return SavedUpload(destination, display_filename)