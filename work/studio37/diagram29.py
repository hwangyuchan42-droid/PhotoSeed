"""Shared callout drawing for PNG and SVG."""
from PIL import ImageDraw
from math import atan2,cos,sin
INK='#102f40'
GREEN='#006e64'
MUTED='#334d5c'
def arrow(x,y,tx,ty,side,sz):
    angle=atan2(ty-y,tx-x)
    length=min(sz,abs(tx-x)*.42)
    head=[(tx,ty)]+[(round(tx-length*cos(angle+o)),round(ty-length*sin(angle+o))) for o in (.43,-.43)]
    return dict(line=[(x,y),(tx,ty)],head=head)

def paint_arrows(canvas,arr):
    d=ImageDraw.Draw(canvas)
    for a in arr:
        d.line(a['line'],fill='#ffffff',width=10)
        d.line(a['line'],fill=GREEN,width=5)
        d.line(a['head']+[a['head'][0]],fill='white',width=7,joint='curve')
        d.polygon(a['head'],fill=GREEN)
def svg_arrows(arr):
    def pts(v):return ' '.join(f'{x},{y}' for x,y in v)
    return [f'<g id="arrow-{i+1}"><polyline points="{pts(a["line"])}" fill="none" stroke="white" stroke-width="10"/><polyline points="{pts(a["line"])}" fill="none" stroke="{GREEN}" stroke-width="5"/><polygon points="{pts(a["head"])}" fill="{GREEN}" stroke="white" stroke-width="6" paint-order="stroke"/></g>' for i,a in enumerate(arr)]

