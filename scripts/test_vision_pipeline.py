import argparse
from pathlib import Path
import inspect

NAMES = ['insecure_login.png','secure_login.png','insecure_registration.png','insecure_payment.png','sample_ui_recording.mp4']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset', choices=NAMES+['all'],default='insecure_login.png')
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    from app.services.vision_service import VisionService
    from app.agents import visual_auditor_agent
    service = VisionService()
    for name in NAMES if args.asset == 'all' else [args.asset]:
        path = Path('sample_data/ui_assets')/name
        print('\n',name,flush=True)
        if not args.live:
            frames = service.prepare_asset(path)
            print('Offline: prepared',len(frames),'frame(s)')
            if not frames or (path.suffix == '.png' and len(frames)!=1):
                raise ValueError('Unexpected frame count')
            continue
        state = {'ui_path':str(path)}
        sig = inspect.signature(visual_auditor_agent)
        try:
            sig.bind(state, vision_service=service)
        except TypeError:
            raise SystemExit(f'Agent signature mismatch: {sig}. No inference requested for this asset.')
        result = visual_auditor_agent(state, vision_service=service)
        if result.get('errors'):
            raise SystemExit('Agent reported an error; do not count as clean.')
        findings = result['visual_findings']
        print('Findings:',len(findings))
        for finding in findings:
            print(finding.model_dump_json(indent=2))

if __name__ == '__main__':
    main()
