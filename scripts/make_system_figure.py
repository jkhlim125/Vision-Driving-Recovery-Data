"""Draws figures/system.svg: the four stages (collect, train, evaluate, judge), own parts solid, external dashed."""
W, H = 1000, 392
cols = [(20, "COLLECT"), (276, "TRAIN"), (532, "EVALUATE"), (788, "JUDGE")]
bw, bh = 196, 58
boxes = {
    'A': (0, 0, True, "DonkeySim", "camera frame + car position"),
    'B': (0, 1, False, "Simulator client", "CTE from the centre-line map"),
    'C': (0, 2, False, "PD expert", "steer = 1.0·CTE + 5.0·ΔCTE"),
    'D': (0, 3, False, "Frame + expert steer", "who drives differs by method"),
    'E': (1, 0, True, "PilotNet CNN", "one frame → one steering value"),
    'F': (1, 1, False, "Training", "MSE to the expert's steering"),
    'G': (2, 0, True, "DonkeySim", "new background every launch"),
    'H': (2, 1, False, "Block evaluation", "all models, the same starts"),
    'I': (2, 2, False, "Closed loop, ~20 Hz", "frame → model → steer → sim"),
    'J': (3, 0, False, "Predictions, rules", "committed before each test"),
    'K': (3, 1, False, "Judge script", "paired bootstrap over blocks"),
    'L': (3, 2, False, "Verdict", "correct · wrong · no verdict"),
}
ys = [46, 128, 210, 292]
INK, INK2, LINE = "#1f2329", "#5b616b", "#9aa0a8"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
     '<rect width="100%" height="100%" fill="#ffffff"/>',
     f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{INK2}"/></marker></defs>']
for x, t in cols:
    o.append(f'<text x="{x}" y="26" font-size="12" font-weight="700" letter-spacing="1.2" fill="{INK2}">{t}</text>')
pos = {}
for k, (c, r, ext, t, sub) in boxes.items():
    x = cols[c][0]; y = ys[r]; pos[k] = (x, y)
    dash = ' stroke-dasharray="5 4"' if ext else ''
    o.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="4" fill="#ffffff" stroke="{LINE if ext else INK}" stroke-width="1.5"{dash}/>')
    o.append(f'<text x="{x + 12}" y="{y + 24}" font-size="14.5" font-weight="700" fill="{INK}">{t}</text>')
    o.append(f'<text x="{x + 12}" y="{y + 44}" font-size="12" fill="{INK2}">{sub}</text>')
arrow = f'stroke="{INK2}" stroke-width="1.4" fill="none" marker-end="url(#a)"'
for a, b in [('A', 'B'), ('B', 'C'), ('C', 'D'), ('E', 'F'), ('G', 'H'), ('H', 'I'), ('J', 'K'), ('K', 'L')]:
    x, y = pos[a]
    o.append(f'<line x1="{x + bw / 2}" y1="{y + bh}" x2="{x + bw / 2}" y2="{pos[b][1] - 2}" {arrow}/>')
xd, yd = pos['D']; xf, yf = pos['F']; xh, _ = pos['H']; xi, yi = pos['I']; xk, yk = pos['K']
o.append(f'<path d="M{xd + bw},{yd + bh / 2} H{xd + bw + 24} V{yf + bh / 2} H{xf - 2}" {arrow}/>')
o.append(f'<text x="{xd + bw + 30}" y="{yd + bh / 2 + 4}" font-size="11.5" fill="{INK2}">24k training frames per model</text>')
o.append(f'<line x1="{xf + bw}" y1="{yf + bh / 2}" x2="{xh - 2}" y2="{yf + bh / 2}" {arrow}/>')
o.append(f'<text x="{xf + bw + 3}" y="{yf + bh / 2 - 7}" font-size="11.5" fill="{INK2}">20 models</text>')
o.append(f'<path d="M{xi + bw},{yi + bh / 2} H{xi + bw + 24} V{yk + bh / 2} H{xk - 2}" {arrow}/>')
o.append(f'<text x="{xi + bw + 4}" y="{yi + bh / 2 + 19}" font-size="11.5" fill="{INK2}">episodes</text>')
ly = 372
o.append(f'<rect x="20" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{INK}" stroke-width="1.5"/><text x="54" y="{ly}" font-size="12" fill="{INK2}">built in this project</text>')
o.append(f'<rect x="210" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="244" y="{ly}" font-size="12" fill="{INK2}">external: simulator, model architecture</text>')
o.append('</svg>')
open('figures/system.svg', 'w').write('\n'.join(o) + '\n')
