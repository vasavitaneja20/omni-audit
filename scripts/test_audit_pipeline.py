"""Manual smoke test. Run from the repository root with python -m scripts.test_audit_pipeline."""
import argparse
from pathlib import Path
from time import perf_counter
from datetime import datetime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset', default='insecure_login.png')
    p.add_argument('--live', action='store_true', help='Send synthetic inputs to Gemini')
    args = p.parse_args()
    if args.asset not in {'insecure_login.png','secure_login.png','insecure_registration.png','insecure_payment.png','sample_ui_recording.mp4'}:
        p.error('Choose a generated sample filename only.')
    pdf = Path('sample_data/policies/sample_security_policy.pdf')
    ui = Path('sample_data/ui_assets') / args.asset
    for path in (pdf, ui):
        if not path.is_file() or not path.stat().st_size:
            p.error(f'Missing or empty: {path}')
        print(path, path.stat().st_size, 'bytes')
    from app.agents import run_compliance_audit
    if not args.live:
        print('Files and import OK. No audit run. Add --live to run Gemini.')
        return
    start = perf_counter()
    state = run_compliance_audit(pdf_path=str(pdf), ui_path=str(ui))
    report = state['final_report']
    md = state['report_markdown']
    visual = state['visual_findings']
    ids = [v.finding_id for v in visual]
    refs = [f.visual_finding_id for f in report.findings]
    if len(set(ids)) != len(ids) or sorted(ids) != sorted(refs):
        raise ValueError('Duplicate or mismatched visual/report finding IDs')
    if not md.strip() or not report.summary.strip():
        raise ValueError('Empty Markdown or report summary')
    print(f'Elapsed: {perf_counter()-start:.2f}s | Visual: {len(ids)} | Report: {len(refs)} | Score: {report.compliance_score}')
    print(report.summary)
    by_id = {v.finding_id:v for v in visual}
    for f in report.findings:
        v = by_id[f.visual_finding_id]
        print(v.title, v.severity, f.status)
        print('Evidence:', [(c.page,c.chunk_id) for c in f.policy_evidence])
        print('Remediation:', f.remediation)
        status = getattr(f.status,'value',f.status)
        if status in ('compliant','non_compliant') and not f.policy_evidence:
            raise ValueError('Decision lacks policy evidence')
    out = Path('audit_outputs') / (ui.stem + datetime.now().strftime('_%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True)
    (out/'report.json').write_text(report.model_dump_json(indent=2), encoding='utf-8')
    (out/'report.md').write_text(md, encoding='utf-8')
    print('Saved:', out)


if __name__ == '__main__':
    main()
