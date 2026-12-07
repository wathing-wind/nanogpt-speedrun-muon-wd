"""Builds poster.html (portrait, 90 cm x 120 cm) from the run logs. Charts and diagrams are plain inline SVG.
Usage: python3 build_poster.py   (then render with render.sh)
The earlier A0 landscape version is kept in old_A0_landscape/.
"""
import json, os, glob, html, math

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, '..', 'experiments', 'npu_logs')
D = json.load(open(os.path.join(HERE, 'data_npu.json')))

# palette (validated: blue / orange / aqua, light mode; every series is direct-labelled)
BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = '#257de0', '#f47230', '#00b894', '#8c8c8c', '#191919', '#5c5c5c', '#e4e4e4'
BLUE_LT, ORANGE_DK, AQUA_DK = '#dcebfb', '#c24f12', '#007a62'


def esc(t):
    return html.escape(str(t))


def svg(w, h, parts, extra=''):
    return (f'<svg viewBox="0 0 {w:.0f} {h:.0f}" width="100%" xmlns="http://www.w3.org/2000/svg"{extra}>'
            + ''.join(parts) + '</svg>')


def arrow_defs(uid, colors):
    out = ['<defs>']
    for name, col in colors.items():
        out.append(f'<marker id="{uid}-{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
                   f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
    out.append('</defs>')
    return ''.join(out)


class Chart:
    def __init__(self, w, h, xr, yr, ml=150, mr=40, mt=30, mb=110):
        self.w, self.h, self.xr, self.yr = w, h, xr, yr
        self.ml, self.mr, self.mt, self.mb = ml, mr, mt, mb
        self.parts = []

    def X(self, x):
        a, b = self.xr
        return self.ml + (x - a) / (b - a) * (self.w - self.ml - self.mr)

    def Y(self, y):
        a, b = self.yr
        return self.h - self.mb - (y - a) / (b - a) * (self.h - self.mt - self.mb)

    def axes(self, xt, yt, xlabel, ylabel, yfmt='{:g}', xfmt='{:g}'):
        p = self.parts
        for v in yt:
            y = self.Y(v)
            p.append(f'<line x1="{self.ml}" x2="{self.w-self.mr}" y1="{y}" y2="{y}" stroke="{GRID}" stroke-width="2"/>')
            p.append(f'<text x="{self.ml-16}" y="{y+10}" text-anchor="end" class="tick">{yfmt.format(v)}</text>')
        for v in xt:
            p.append(f'<text x="{self.X(v)}" y="{self.h-self.mb+44}" text-anchor="middle" class="tick">{xfmt.format(v)}</text>')
        y0 = self.h - self.mb
        p.append(f'<line x1="{self.ml}" x2="{self.w-self.mr}" y1="{y0}" y2="{y0}" stroke="{INK2}" stroke-width="2.5"/>')
        p.append(f'<text x="{(self.ml+self.w-self.mr)/2}" y="{self.h-14}" text-anchor="middle" class="axl">{esc(xlabel)}</text>')
        if ylabel:
            p.append(f'<text transform="translate(34,{(self.mt+self.h-self.mb)/2}) rotate(-90)" text-anchor="middle" class="axl">{esc(ylabel)}</text>')

    def vline(self, x, label):
        X = self.X(x)
        self.parts.append(f'<line x1="{X}" x2="{X}" y1="{self.mt}" y2="{self.h-self.mb}" stroke="{INK2}" stroke-width="2.5" stroke-dasharray="10 8"/>')
        self.parts.append(f'<text x="{X+12}" y="{self.mt+30}" class="note">{esc(label)}</text>')

    def hline(self, y, color=INK2):
        Y = self.Y(y)
        self.parts.append(f'<line x1="{self.ml}" x2="{self.w-self.mr}" y1="{Y}" y2="{Y}" stroke="{color}" stroke-width="2.5" stroke-dasharray="10 8"/>')

    def line(self, pts, color, width=7, dash=None, label=None, ly=None):
        d = ' '.join(f'{"M" if i == 0 else "L"}{self.X(x):.1f},{self.Y(y):.1f}' for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{da}/>')
        if label:
            x, y = pts[-1]
            self.parts.append(f'<circle cx="{self.X(x)}" cy="{self.Y(y)}" r="11" fill="{color}" stroke="#fff" stroke-width="4"/>')
            Ly = self.Y(y) + 12 if ly is None else ly
            self.parts.append(f'<text x="{self.X(x)+24}" y="{Ly}" class="dlab">{label}</text>')

    def svg(self):
        return svg(self.w, self.h, self.parts)


# ---------- 1. result: wall-clock time, baseline vs mine, per platform ----------
def chart_time():
    rows = [('4× H100', 1535, 1006, '−34.5%', '6/6 runs ≤ 3.28'), ('4× Ascend 910C', 4872, 2143, '−56.0%', '5/5 runs ≤ 3.28')]
    w, h = 1500, 470
    x0, L = 40, 1000
    p = []
    for i, (name, base, mine, pct, runs) in enumerate(rows):
        y = 0 + i * 232
        p.append(f'<text x="{x0}" y="{y+40}" class="grp">{esc(name)}</text>')
        p.append(f'<text x="{x0+L}" y="{y+40}" text-anchor="end" class="tick">{esc(runs)}</text>')
        p.append(f'<rect x="{x0}" y="{y+62}" width="{L}" height="62" rx="10" fill="#d9d9d9"/>')
        p.append(f'<text x="{x0+22}" y="{y+105}" class="barin">record #5 · {base} s</text>')
        wm = L * mine / base
        p.append(f'<rect x="{x0}" y="{y+136}" width="{wm}" height="62" rx="10" fill="{BLUE}"/>')
        p.append(f'<text x="{x0+22}" y="{y+179}" class="barin" fill="#fff">mine · {mine} s</text>')
        p.append(f'<text x="{x0+L+40}" y="{y+192}" class="bign">{pct}</text>')
    return svg(w, h, p)


# ---------- 2. the puzzle: decay is behind for most of training ----------
def chart_gap():
    a = dict(D['none']['val']); b = dict(D['whole']['val'])
    pts = [(s, a[s] - b[s]) for s in sorted(a) if s >= 250 and s in b]
    c = Chart(1500, 380, (250, 3700), (-0.025, 0.018), ml=190, mr=150, mt=20, mb=100)
    c.parts.append(f'<rect x="{c.X(250)}" y="{c.Y(0)}" width="{c.X(3700)-c.X(250)}" height="{c.Y(-0.025)-c.Y(0)}" fill="#fdf0e8"/>')
    c.parts.append(f'<rect x="{c.X(250)}" y="{c.Y(0.018)}" width="{c.X(3700)-c.X(250)}" height="{c.Y(0)-c.Y(0.018)}" fill="#eef5fd"/>')
    c.axes([500, 1000, 1500, 2000, 2500, 3000, 3500], [-0.02, -0.01, 0, 0.01], 'training step', 'Δ loss', yfmt='{:+.2f}')
    c.parts.append(f'<text x="{c.X(300)}" y="{c.Y(-0.0215)}" class="zone" fill="{ORANGE_DK}">no decay is ahead</text>')
    c.parts.append(f'<text x="{c.X(300)}" y="{c.Y(0.0125)}" class="zone" fill="{BLUE}">decay is ahead</text>')
    c.hline(0)
    c.vline(2000, 'warm-down starts')
    c.line(pts, BLUE, label=f'{pts[-1][1]:+.3f}')
    return c.svg()


# ---------- 2b. decay helps only on the MLP ----------
def chart_mlp():
    rows = [('attention only', 3.2877 - 3.2855, GRAY), ('MLP only', 3.2877 - 3.2723, BLUE), ('all matrices', 3.2877 - 3.2711, BLUE)]
    w, h, ml, mr = 1500, 262, 330, 130
    X = lambda v: ml + v / 0.018 * (w - ml - mr)
    p = []
    for i, (lab, v, col) in enumerate(rows):
        y = 0 + i * 62
        p.append(f'<text x="{ml-22}" y="{y+46}" text-anchor="end" class="dlab">{esc(lab)}</text>')
        p.append(f'<rect x="{X(0)}" y="{y+12}" width="{max(X(v)-X(0), 6)}" height="52" rx="9" fill="{col}"/>')
        p.append(f'<text x="{X(v)+16}" y="{y+50}" class="dlab">{v*1000:.1f}</text>')
    p.append(f'<text x="{(ml+w-mr)/2}" y="{h-12}" text-anchor="middle" class="axl">loss gained over no decay (×10⁻³), 4× H100, 3700 steps</text>')
    return svg(w, h, p)


# ---------- 3. mechanism diagram: same Muon step, growing vs held norm ----------
def diagram_steps(decay, uid, box=None):
    n, s = 5, 118
    r0 = 250
    a0 = math.radians(54)
    pts, extra = [(r0 * math.cos(a0), r0 * math.sin(a0))], []
    tilt = math.radians(28)  # momentum makes consecutive steps partly outward
    for k in range(n):
        x, y = pts[-1]
        r = math.hypot(x, y); ux, uy = x / r, y / r; tx, ty = -uy, ux
        dx = s * (math.cos(tilt) * tx + math.sin(tilt) * ux)
        dy = s * (math.cos(tilt) * ty + math.sin(tilt) * uy)
        q = (x + dx, y + dy)
        if decay:
            rq = math.hypot(*q); nxt = (q[0] * r0 / rq, q[1] * r0 / rq)
            extra.append((q, nxt))
        else:
            nxt = q
        pts.append(nxt)
    # canvas transform: crop to the content, y up
    R1 = math.hypot(*pts[-1])
    angs = [math.atan2(y, x) for x, y in pts]
    amin, amax = min(angs) - math.radians(8), max(angs) + math.radians(8)
    cloud = [(0, 0)] + pts + [q for q, _ in extra]
    for R in (r0, R1):
        for t in range(0, 21):
            a = amin + (amax - amin) * t / 20; cloud.append((R * math.cos(a), R * math.sin(a)))
    xs, ys = [c[0] for c in cloud], [c[1] for c in cloud]
    bb = (min(xs), max(xs), min(ys), max(ys)) if box is None else box
    padl, padr, padt, padb = 70, 70, 70, 30
    W, H = bb[1] - bb[0] + padl + padr, bb[3] - bb[2] + padt + padb
    ox, oy = padl - bb[0], padt + bb[3]
    T = lambda P: (ox + P[0], oy - P[1])
    p = [arrow_defs(uid, {'o': ORANGE, 'a': AQUA_DK, 'k': INK})]
    p.append(f'<circle cx="{ox}" cy="{oy}" r="9" fill="{INK}"/>')
    # wedges: the angle each step turns W by
    for k in range(n):
        A, B = T(pts[k]), T(pts[k + 1])
        fill = BLUE_LT if k % 2 == 0 else '#c4dcf7'
        p.append(f'<path d="M{ox},{oy} L{A[0]:.1f},{A[1]:.1f} L{B[0]:.1f},{B[1]:.1f} Z" fill="{fill}" stroke="none"/>')
    for k, P in enumerate(pts):
        A = T(P)
        last = k == len(pts) - 1
        p.append(f'<line x1="{ox}" y1="{oy}" x2="{A[0]:.1f}" y2="{A[1]:.1f}" stroke="{INK if last or k == 0 else "#9db8d8"}" '
                 f'stroke-width="{6 if last or k == 0 else 3}"' + (f' marker-end="url(#{uid}-k)"' if last or k == 0 else '') + '/>')
    for k in range(n):
        A = T(pts[k])
        B = T(extra[k][0]) if decay else T(pts[k + 1])
        p.append(f'<line x1="{A[0]:.1f}" y1="{A[1]:.1f}" x2="{B[0]:.1f}" y2="{B[1]:.1f}" stroke="{ORANGE}" stroke-width="8" '
                 f'stroke-linecap="round" marker-end="url(#{uid}-o)"/>')
        if decay:
            Q, N = T(extra[k][0]), T(extra[k][1])
            p.append(f'<line x1="{Q[0]:.1f}" y1="{Q[1]:.1f}" x2="{N[0]:.1f}" y2="{N[1]:.1f}" stroke="{AQUA_DK}" stroke-width="6" '
                     f'marker-end="url(#{uid}-a)"/>')
    # angle labels on first and last wedge
    def wedge_label(k, txt):
        a = (math.atan2(pts[k][1], pts[k][0]) + math.atan2(pts[k + 1][1], pts[k + 1][0])) / 2
        rr = 0.55 * math.hypot(*pts[k])
        X, Y = T((rr * math.cos(a), rr * math.sin(a)))
        p.append(f'<text x="{X:.0f}" y="{Y+12:.0f}" text-anchor="middle" class="wl">{txt}</text>')
    ang = [math.degrees(math.atan2(pts[k + 1][1], pts[k + 1][0]) - math.atan2(pts[k][1], pts[k][0])) for k in range(n)]
    wedge_label(0, f'{ang[0]:.0f}°')
    wedge_label(n - 1, f'{ang[-1]:.0f}°')
    # norm guide arc(s)
    for R, dash in ([(r0, '8 10')] if decay else [(r0, '8 10'), (R1, '8 10')]):
        a1, a2 = amin, amax
        A = T((R * math.cos(a1), R * math.sin(a1))); B = T((R * math.cos(a2), R * math.sin(a2)))
        p.append(f'<path d="M{A[0]:.1f},{A[1]:.1f} A{R},{R} 0 0 0 {B[0]:.1f},{B[1]:.1f}" fill="none" stroke="{GRAY}" stroke-width="3" stroke-dasharray="{dash}"/>')
    E = T(pts[-1])
    if not decay: p.append(f'<text x="{E[0]+40:.0f}" y="{E[1]-24:.0f}" class="wlab">after 5 steps</text>')
    S0 = T(pts[0])
    p.append(f'<text x="{S0[0]+22:.0f}" y="{S0[1]+14:.0f}" class="wlab">W at start</text>')
    if decay:
        Q = T(extra[0][0])
    return svg(W, H, p).replace('<svg ', '<svg class="dg" ', 1), ang, bb


def chart_norm2():
    c = Chart(1000, 400, (0, 3700), (20, 160), ml=110, mr=250, mt=20, mb=100)
    c.axes([0, 1000, 2000, 3000], [40, 80, 120, 160], 'training step', '‖W₁‖ of the MLP')
    c.vline(2000, 'warm-down')
    c.line(D['none']['norm'], GRAY, label=f'no decay {D["none"]["norm"][-1][1]:.0f}')
    c.line(D['whole']['norm'], BLUE, label=f'decay {D["whole"]["norm"][-1][1]:.0f}')
    return c.svg()


# ---------- 4. timing diagram: learning-rate schedule, decay windows, share of the gain kept ----------
def window_losses():
    base = {'none': [3.2840, 3.2816], 'wd_from2000': [3.2817], 'wd_until2000': [3.2771], 'wd_from1000': [3.2712],
            'whole': [3.2702, 3.2751, 3.2699, 3.2749, 3.2759]}
    for f in glob.glob(os.path.join(LOGS, 'npu_s5_timing_rep', '*', 'metrics.json')):
        k = os.path.basename(os.path.dirname(f)).rsplit('_', 1)[0]
        base[k].append(json.load(open(f))['final_val_loss'])
    return base


def diagram_timing():
    L = window_losses()
    m = {k: sum(v) / len(v) for k, v in L.items()}
    lo_, hi_ = m['none'], m['whole']
    gain = lambda v: (lo_ - v) / (lo_ - hi_) * 100
    rows = [('whole run', 'whole', (0, 3700), INK), ('only before warm-down', 'wd_until2000', (0, 2000), AQUA),
            ('from step 1000', 'wd_from1000', (1000, 3700), BLUE), ('only in warm-down', 'wd_from2000', (2000, 3700), ORANGE),
            ('no decay', 'none', None, GRAY)]
    w, h = 3180, 670
    lab_r, t0, t1 = 600, 640, 1880      # label right edge, timeline x-range
    g0, g1 = 2160, 3080                  # gain axis x-range (-20% .. 140%)
    TX = lambda s: t0 + s / 3700 * (t1 - t0)
    GX = lambda g: g0 + (min(max(g, -20), 140) + 20) / 160 * (g1 - g0)
    p = []
    # learning-rate schedule band
    top, base = 30, 170
    p.append(f'<path d="M{TX(0)},{base} L{TX(0)},{top} L{TX(2000)},{top} L{TX(3700)},{base} Z" fill="{BLUE_LT}"/>')
    p.append(f'<path d="M{TX(0)},{top} L{TX(2000)},{top} L{TX(3700)},{base}" fill="none" stroke="{BLUE}" stroke-width="6"/>')
    p.append(f'<text x="{TX(80)}" y="{top+56}" class="dlab">learning rate η and decay ηλ</text>')
    p.append(f'<text x="{lab_r}" y="{top+80}" text-anchor="end" class="grp">schedule</text>')
    p.append(f'<line x1="{TX(2000)}" x2="{TX(2000)}" y1="{top-20}" y2="{h-110}" stroke="{INK2}" stroke-width="3" stroke-dasharray="10 8"/>')
    p.append(f'<text x="{TX(2000)+14}" y="{top+104}" class="note">warm-down</text>')
    # gain axis
    for g in (0, 50, 100):
        p.append(f'<line x1="{GX(g)}" x2="{GX(g)}" y1="{base+30}" y2="{h-110}" stroke="{INK2 if g in (0, 100) else GRID}" stroke-width="{3 if g in (0, 100) else 2}"/>')
        p.append(f'<text x="{GX(g)}" y="{h-66}" text-anchor="middle" class="tick">{g}%</text>')
    p.append(f'<text x="{(g0+g1)/2}" y="{top+40}" text-anchor="middle" class="grp">share of the gain kept</text>')
    p.append(f'<text x="{(g0+g1)/2}" y="{top+86}" text-anchor="middle" class="tick">black bar = mean, dot = one run</text>')
    for s_ in (0, 1000, 2000, 3000, 3700):
        p.append(f'<text x="{TX(s_)}" y="{h-66}" text-anchor="middle" class="tick">{s_}</text>')
    p.append(f'<text x="{(t0+t1)/2}" y="{h-14}" text-anchor="middle" class="axl">training step (decay is on where the bar is coloured)</text>')
    for i, (lab, k, win, col) in enumerate(rows):
        y = base + 58 + i * 72
        p.append(f'<text x="{lab_r}" y="{y+14}" text-anchor="end" class="dlab">{esc(lab)} <tspan class="tick">({len(L[k])} runs)</tspan></text>')
        p.append(f'<line x1="{TX(0)}" x2="{TX(3700)}" y1="{y}" y2="{y}" stroke="{GRID}" stroke-width="10" stroke-linecap="round"/>')
        if win:
            p.append(f'<line x1="{TX(win[0])+8}" x2="{TX(win[1])-8}" y1="{y}" y2="{y}" stroke="{col}" stroke-width="40" stroke-linecap="round"/>')
        g = gain(m[k])
        p.append(f'<rect x="{min(GX(0), GX(g))}" y="{y-24}" width="{max(abs(GX(g)-GX(0)), 5)}" height="48" rx="8" fill="{col}" fill-opacity="0.32"/>')
        p.append(f'<line x1="{GX(g)}" x2="{GX(g)}" y1="{y-30}" y2="{y+30}" stroke="{INK}" stroke-width="7" stroke-linecap="round"/>')
        for v in L[k]:
            p.append(f'<circle cx="{GX(gain(v))}" cy="{y}" r="11" fill="{col}" stroke="#fff" stroke-width="3"/>')
        if k not in ('whole', 'none'):
            p.append(f'<text x="{g0-30}" y="{y+14}" text-anchor="end" class="pct">{g:.0f}%</text>')
    return svg(w, h, p), {k: round(gain(v), 1) for k, v in m.items()}


# ---------- 5. NPU step time ----------
def chart_npu():
    rows = [('record #5 port (eager)', 957.5, GRAY), ('+ fused ops = Stage 1', 518.9, BLUE),
            ('Stage 2, fp32 soft-cap', 723.3, ORANGE), ('Stage 2, bf16 soft-cap', 582.4, BLUE)]
    w, h, ml, mr = 1000, 320, 470, 110
    X = lambda v: ml + v / 1000 * (w - ml - mr)
    p = []
    for i, (lab, v, col) in enumerate(rows):
        y = 0 + i * 68
        p.append(f'<text x="{ml-18}" y="{y+44}" text-anchor="end" class="dlab">{esc(lab)}</text>')
        p.append(f'<rect x="{X(0)}" y="{y+12}" width="{X(v)-X(0)}" height="50" rx="8" fill="{col}"/>')
        p.append(f'<text x="{X(v)+14}" y="{y+48}" class="dlab">{v:.0f}</text>')
    p.append(f'<text x="{(ml+w-mr)/2}" y="{h-12}" text-anchor="middle" class="axl">ms per step, 4× 910C (8 dies)</text>')
    return svg(w, h, p)


def main():
    tim, gains = diagram_timing()
    b0 = diagram_steps(False, 'nd')[2]; b1 = diagram_steps(True, 'wd')[2]
    box = (min(b0[0], b1[0]), max(b0[1], b1[1]), min(b0[2], b1[2]), max(b0[3], b1[3]))
    d0, ang0, _ = diagram_steps(False, 'nd', box)   # same scale in both panels: the step arrows really are equal
    d1, ang1, _ = diagram_steps(True, 'wd', box)
    tpl = open(os.path.join(HERE, 'poster_template.html')).read()
    rep = {'{{TIME}}': chart_time(), '{{GAP}}': chart_gap(), '{{MLP}}': chart_mlp(), '{{STEP_NODECAY}}': d0,
           '{{STEP_DECAY}}': d1, '{{NORM}}': chart_norm2(), '{{TIMING}}': tim, '{{NPU}}': chart_npu(),
           '{{G_UNTIL}}': f"{gains['wd_until2000']:.0f}", '{{G_FROM2000}}': f"{gains['wd_from2000']:.0f}",
           '{{G_FROM1000}}': f"{gains['wd_from1000']:.0f}"}
    for k, v in rep.items():
        tpl = tpl.replace(k, v)
    open(os.path.join(HERE, 'poster.html'), 'w').write(tpl)
    print('gain kept (%):', gains, '| diagram angles:', [round(a) for a in ang0], [round(a) for a in ang1])


if __name__ == '__main__':
    main()
