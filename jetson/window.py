"""Show the last decision on the Jetson's desktop: python3 -m jetson.window"""

import os
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk

LATEST = Path("/dev/shm/so101_latest.npz")
JOINTS = ("base", "shoulder", "elbow", "wrist bend", "wrist turn", "gripper")
root = tk.Tk()
root.title("SO-101: decisions on the Jetson")
root.configure(bg="#16181d")
style = dict(bg="#16181d", fg="#e8e8e8")
title = tk.Label(root, text="Waiting for images ...", font=("DejaVu Sans", 20, "bold"), **style)
title.pack(pady=(14, 6))
row = tk.Frame(root, bg="#16181d")
row.pack(padx=14)
pictures = []
for column, name in enumerate(("front camera", "wrist camera")):
    tk.Label(row, text=name, font=("DejaVu Sans", 13), **style).grid(row=0, column=column)
    pictures.append(tk.Label(row, bg="#16181d"))
    pictures[-1].grid(row=1, column=column, padx=6)
plot = tk.Canvas(root, width=1290, height=230, bg="#16181d", highlightthickness=0)
plot.pack(pady=10)
COLORS = ("#5aa9e6", "#f4a259", "#7bc47f", "#c792ea", "#e6c35a", "#e66a6a")
seen = None


def refresh():
    global seen
    try:
        stamp = os.stat(LATEST).st_mtime_ns
        if stamp != seen:
            data = np.load(LATEST)
            draw(data)
            seen = stamp
    except FileNotFoundError:
        pass
    root.after(30, refresh)


def draw(data):
    title["text"] = f"{data['name']}    decision {int(data['count']) + 1}    {float(data['ms']):.0f} ms"
    for label, image in zip(pictures, data["images"]):
        label.image = ImageTk.PhotoImage(Image.fromarray(image).resize((640, 480)))
        label["image"] = label.image
    actions = np.degrees(data["actions"])
    plot.delete("all")
    plot.create_text(20, 12, anchor="w", fill="#e8e8e8", font=("DejaVu Sans", 12),
                     text=f"planned joint angles for the next {len(actions)} steps ({len(actions) / 30:.1f} s)")
    low, high = min(actions.min(), -110), max(actions.max(), 110)
    for joint, color in enumerate(COLORS):
        points = [v for i, a in enumerate(actions[:, joint])
                  for v in (20 + 1050 * i / (len(actions) - 1), 220 - 190 * (a - low) / (high - low))]
        plot.create_line(points, fill=color, width=3)
        plot.create_text(1100, 45 + 30 * joint, anchor="w", text=JOINTS[joint], fill=color, font=("DejaVu Sans", 13))


refresh()
root.mainloop()
