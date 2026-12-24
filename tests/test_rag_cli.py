from pathlib import Path

from scripts.test_rag_pipeline import run


def test_offline_cli_extracts_and_chunks_without_live_embeddings(
	tmp_path: Path, capsys
) -> None:
	pdf_path = Path("sample_data/policies/sample_security_policy.pdf")

	assert run(["--pdf", str(pdf_path)]) == 0
	output = capsys.readouterr().out
	assert "OFFLINE preview" in output
	assert "Pages: 8" in output
	assert "Pass --live" in output
	assert "similarity" not in output.lower()