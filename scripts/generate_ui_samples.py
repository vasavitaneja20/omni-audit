from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np

OUT = Path('sample_data/ui_assets')

def font(size):
    for name in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError('Install Arial or DejaVu Sans')

def screen(title, fields, action, consent=False):
    im = Image.new('RGB', (960, 720), '#edf2fa')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((185, 55, 775, 665), 22, 'white')
    def label(y, value, size=23, color='#172943'):
        d.text((240, y), value, font=font(size), fill=color)
    label(95, 'NORTHBANK   /   DEMO', 18, '#2653a6')
    label(145, title, 36)
    for i, (name, value) in enumerate(fields):
        y = 230 + 120*i
        if name:
            label(y, name, 20)
        d.rounded_rectangle((240,y+33,720,y+95),8,'#f7faff','#71829c',2)
        d.text((258,y+49),value,font=font(23),fill='#172943' if name else '#576580')
    if consent:
        d.rectangle((240,475,264,499),fill='#214ca2')
        d.line([(245,486),(251,493),(260,480)],fill='white',width=3)
        d.text((277,474),'Send me optional marketing emails',font=font(21),fill='#172943')
    d.rounded_rectangle((240,545,720,610),10,'#214ca2')
    d.text((480,577),action,font=font(23),anchor='mm',fill='white')
    return im

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    email = ('Email', 'demo@example.com')
    images = {
        'insecure_login': screen('Sign in', [email, ('Password','DemoOnly!47')], 'Sign in'),
        'secure_login': screen('Sign in', [email, ('Password','***********')], 'Sign in'),
        'insecure_registration': screen('Create account', [('', 'Full name'), ('','Email address')], 'Register', True),
        'insecure_payment': screen('Saved payment method', [('Cardholder','Demo Customer'), ('Saved card number','4242 4242 4242 4242')], 'Use saved card'),
    }
    video = OUT/'sample_ui_recording.mp4'
    paths = [OUT/(name+'.png') for name in images]
    if any(p.exists() for p in paths+[video]):
        raise SystemExit('Sample names already exist. Move them before regenerating.')
    for p, im in zip(paths, images.values()):
        im.save(p)
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(960,720))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder unavailable; PNGs were saved.')
    try:
        for key in ('insecure_login','insecure_registration','insecure_payment','secure_login','insecure_login'):
            frame = cv2.cvtColor(np.asarray(images[key]),cv2.COLOR_RGB2BGR)
            for _ in range(20):
                writer.write(frame)
    finally:
        writer.release()
    print('Saved four PNGs and a 10-second MP4 in', OUT)

if __name__ == '__main__':
    main()
