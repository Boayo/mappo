import json
from pathlib import Path


SOURCE = Path(r"C:\Users\Administrator\Downloads\training_results.jsonl")
OUTPUT = Path(r"C:\mappo\analysis\amacollision_stage1_training_diagnostics.svg")

rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
by_iteration = {}
for row in rows:
    by_iteration[int(row["training_iteration"])] = row
lineage = [by_iteration[key] for key in sorted(by_iteration)]
episodes = [float(row["episodes_total"]) for row in lineage]
rewards = [float(row["episode_reward_mean"]) for row in lineage]
lengths = [float(row["episode_len_mean"]) for row in lineage]
window = 25
smooth = [sum(rewards[i - window + 1:i + 1]) / window for i in range(window - 1, len(rewards))]
smooth_episodes = episodes[window - 1:]

WIDTH, HEIGHT = 1500, 1180
LEFT, RIGHT = 110, 1450
PANEL_H = 285
TOPS = [80, 450, 820]


def scale(value, lo, hi, out_lo, out_hi):
    return out_lo + (value - lo) * (out_hi - out_lo) / (hi - lo)


def make_path(points):
    return " ".join(("M" if i == 0 else "L") + " %.2f %.2f" % point for i, point in enumerate(points))


def panel(svg, top, title, xs, ys, y_lo, y_hi, x_lo, x_hi, ylabel, smooth_data=None, markers=()):
    bottom = top + PANEL_H
    svg.append('<text x="%d" y="%d" class="title">%s</text>' % (LEFT, top - 24, title))
    svg.append('<line x1="%d" y1="%d" x2="%d" y2="%d" class="axis"/>' % (LEFT, bottom, RIGHT, bottom))
    svg.append('<line x1="%d" y1="%d" x2="%d" y2="%d" class="axis"/>' % (LEFT, top, LEFT, bottom))
    for i in range(6):
        xv = x_lo + (x_hi - x_lo) * i / 5.0
        px = scale(xv, x_lo, x_hi, LEFT, RIGHT)
        svg.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" class="grid"/>' % (px, top, px, bottom))
        svg.append('<text x="%.2f" y="%d" class="tick" text-anchor="middle">%d</text>' % (px, bottom + 26, round(xv)))
    for i in range(6):
        yv = y_lo + (y_hi - y_lo) * i / 5.0
        py = scale(yv, y_lo, y_hi, bottom, top)
        svg.append('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" class="grid"/>' % (LEFT, py, RIGHT, py))
        svg.append('<text x="%d" y="%.2f" class="tick" text-anchor="end">%.1f</text>' % (LEFT - 12, py + 5, yv))
    pts = [(scale(x, x_lo, x_hi, LEFT, RIGHT), scale(y, y_lo, y_hi, bottom, top)) for x, y in zip(xs, ys) if x_lo <= x <= x_hi]
    svg.append('<path d="%s" class="raw"/>' % make_path(pts))
    if smooth_data:
        sx, sy = smooth_data
        pts = [(scale(x, x_lo, x_hi, LEFT, RIGHT), scale(y, y_lo, y_hi, bottom, top)) for x, y in zip(sx, sy) if x_lo <= x <= x_hi]
        svg.append('<path d="%s" class="smooth"/>' % make_path(pts))
    for value, label, color, dash in markers:
        if x_lo <= value <= x_hi:
            px = scale(value, x_lo, x_hi, LEFT, RIGHT)
            svg.append('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="%s" stroke-width="2" stroke-dasharray="%s"/>' % (px, top, px, bottom, color, dash))
            svg.append('<text x="%.2f" y="%d" fill="%s" class="marker">%s</text>' % (px + 6, top + 20, color, label))
    svg.append('<text x="%d" y="%d" class="label" text-anchor="middle">Cumulative episodes</text>' % ((LEFT + RIGHT) // 2, bottom + 57))
    mid = (top + bottom) // 2
    svg.append('<text x="34" y="%d" class="label" text-anchor="middle" transform="rotate(-90 34 %d)">%s</text>' % (mid, mid, ylabel))


svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (WIDTH, HEIGHT, WIDTH, HEIGHT)]
svg.append('''<style>
text { font-family: Arial, sans-serif; fill: #1f2933; }
.title { font-size: 24px; font-weight: 700; }
.label { font-size: 17px; font-weight: 600; }
.tick { font-size: 14px; fill: #52606d; }
.marker { font-size: 14px; font-weight: 600; }
.axis { stroke: #334e68; stroke-width: 1.5; }
.grid { stroke: #d9e2ec; stroke-width: 1; }
.raw { fill: none; stroke: #8aa6c1; stroke-width: 1.2; opacity: .62; }
.smooth { fill: none; stroke: #005a9c; stroke-width: 3.2; }
</style>''')
svg.append('<rect width="100%" height="100%" fill="#ffffff"/>')
panel(svg, TOPS[0], "Stage 1 reward: final checkpoint lineage", episodes, rewards,
      min(rewards) - 2, max(rewards) + 2, 0, 3001, "episode_reward_mean",
      (smooth_episodes, smooth),
      ((802, "recovery replay", "#b35c00", "8 6"), (2746, "manual resume", "#7b2cbf", "8 6")))
panel(svg, TOPS[1], "Final 600 episodes", episodes, rewards, 22, 42, 2400, 3001,
      "episode_reward_mean", (smooth_episodes, smooth),
      ((2746, "manual resume", "#7b2cbf", "8 6"), (3000, "target", "#2a7f62", "3 5")))
panel(svg, TOPS[2], "Episode length is constant", episodes, lengths, 99, 105, 0, 3001,
      "episode_len_mean")
svg.append('<text x="110" y="1160" font-size="14" fill="#52606d">Raw JSONL: 1051 rows; canonical final lineage after replay removal: 1021 iterations.</text>')
svg.append('</svg>')
OUTPUT.write_text("\n".join(svg), encoding="utf-8")
print(OUTPUT)
