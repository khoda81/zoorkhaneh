"""Pygame controls and readouts for the interactive player."""

from statistics import NormalDist, median

import pygame as pg
from zoorkhaneh.collectors.player import Recording
from zoorkhaneh.config import LatentMode

BG = "#10141c"
PANEL = "#191f2a"
LINE = "#323d4e"
MUTED = "#a4b2c7"
TEXT = "#f4f6fb"
MINT = "#60e6bc"
VIOLET = "#b5a4ff"
AMBER = "#ffca78"
RED = "#ff848c"
NORMAL = NormalDist()


def quantile(pixel, width):
    # The outermost pixel centers are finite, even when dragging past an end.
    return NORMAL.inv_cdf(min(width - 0.5, max(0.5, pixel)) / width)


def number(value):
    if value is None:
        return "—"
    text = f"{value:.5g}"
    return text if len(text) <= 9 else f"{value:.3g}"


class HUD:
    def __init__(self, env_id, gamma):
        self.env_id = env_id
        self.gamma = gamma
        self.body = pg.font.SysFont("dejavusans,arial", 14)
        self.small = pg.font.SysFont("dejavusans,arial", 12)
        self.title = pg.font.SysFont("dejavusans,arial", 17, bold=True)
        self.mono = pg.font.SysFont("dejavusansmono,couriernew", 15)
        self.buttons = []
        self.slider = pg.Rect(0, 0, 0, 0)
        self.dragging = False
        self.coordinate = 0
        self.scale = None
        self.offset = 0
        self.zoom = 1

    def adjust(self, key, actor):
        if key == "f5":
            modes = list(LatentMode)
            actor.select(modes[(modes.index(actor.mode) + 1) % len(modes)])
        else:
            p = NORMAL.cdf(actor.z[self.coordinate])
            actor.pin(
                self.coordinate, quantile(p * 1000 + (1 if key == "f7" else -1), 1000)
            )

    def handle(self, event, actor):
        if event.type == pg.WINDOWFOCUSLOST:
            self.dragging = False
        if event.type == pg.MOUSEWHEEL:
            self.offset = max(0, self.offset - event.y)
        if event.type not in (pg.MOUSEBUTTONDOWN, pg.MOUSEMOTION, pg.MOUSEBUTTONUP):
            return
        if event.type != pg.MOUSEMOTION and event.button != 1:
            return
        x, y = (round(v / self.zoom) for v in event.pos)
        if event.type == pg.MOUSEBUTTONDOWN:
            for rect, command in self.buttons:
                if rect.collidepoint(x, y):
                    if isinstance(command, LatentMode):
                        if command != actor.mode:
                            actor.select(command)
                    elif command == "coordinate":
                        self.coordinate = (self.coordinate + 1) % len(actor.z)
                    elif command in ("-", "+"):
                        self.scale = min(
                            1e39,
                            max(
                                1e-45,
                                (self.scale or 1) * (2 if command == "+" else 0.5),
                            ),
                        )
                    else:
                        return command
                    return
            self.dragging = self.slider.collidepoint(x, y)
        if self.dragging:
            actor.pin(self.coordinate, quantile(x - self.slider.x, self.slider.width))
            if event.type == pg.MOUSEBUTTONUP:
                self.dragging = False

    def text(self, x, y, label, color=TEXT, font=None, align="left", limit=None):
        font = font or self.body
        if limit and limit < font.size(label)[0]:
            while label and limit < font.size(label + "…")[0]:
                label = label[:-1]
            label += "…"
        image = font.render(label, True, color)
        rect = image.get_rect(centery=y)
        setattr(rect, align, x)
        self.canvas.blit(image, rect)

    def button(self, rect, label, command, active=None):
        self.buttons.append((rect, command))
        hover = rect.collidepoint(self.pointer)
        pg.draw.rect(
            self.canvas, active or (LINE if hover else "#242d3c"), rect, border_radius=6
        )
        self.text(*rect.center, label, BG if active else TEXT, self.body, "centerx")

    def latent(self, actor, x, width):
        z = actor.z[self.coordinate]
        p = NORMAL.cdf(z)
        self.text(x, 100, "Latent z", font=self.title)
        if 1 < len(actor.z):
            self.button(
                pg.Rect(x + 92, 85, 66, 30),
                f"{self.coordinate + 1}/{len(actor.z)}",
                "coordinate",
            )
        self.text(x + width, 100, f"{z:+.4g}   {p:.1%}", VIOLET, self.mono, "right")
        for i, mode in enumerate(LatentMode):
            rect = pg.Rect(x + i * (width + 6) // 3, 125, (width - 12) // 3, 34)
            self.button(
                rect, mode.value.title(), mode, VIOLET if mode == actor.mode else None
            )

        left, y, length = x + 5, 194, width - 10
        self.slider = pg.Rect(left, y - 20, length, 58)
        # Gaussian qbar: uniform probability, decimal ticks sized by local spacing.
        for i in range(-30, 31):
            value = i / 10
            step = 1 if i % 10 == 0 else 0.5 if i % 5 == 0 else 0.1
            spacing = length * NORMAL.pdf(value) * step
            if spacing < 6:
                continue
            tick = left + round(length * NORMAL.cdf(value))
            strength = min(1.0, spacing / 45)
            color = pg.Color(LINE).lerp(pg.Color(VIOLET), strength)
            pg.draw.line(
                self.canvas, color, (tick, y), (tick, y + 4 + round(10 * strength))
            )
            if 35 <= spacing:
                self.text(tick, y + 28, f"{value:g}", MUTED, self.small, "centerx")
        thumb = left + round(p * length)
        pg.draw.line(self.canvas, LINE, (left, y), (left + length, y), 3)
        pg.draw.line(self.canvas, VIOLET, (left, y), (thumb, y), 3)
        pg.draw.circle(self.canvas, VIOLET, (thumb, y), 9)
        pg.draw.circle(self.canvas, BG, (thumb, y), 4)

    def actions(self, values, mapping, x, width, bottom):
        best = int(values.argmax())
        gaps = float(values[best]) - values.astype(float)
        if self.scale is None and gaps.any():
            self.scale = float(median(gaps[gaps != 0]))
        scale = self.scale or 1
        right = x + width
        self.text(x, 278, "Action returns", font=self.title)
        self.text(right, 278, f"Pick  {best}", MINT, self.mono, "right")
        self.text(x, 313, "Action", MUTED, self.small)
        self.text(right - 132, 313, "Q", MUTED, self.small, "right")
        self.text(right, 313, "Gap to best", MUTED, self.small, "right")

        top = 331
        available = bottom - top - 65
        count = min(len(values), available // 31)
        self.offset = min(self.offset, len(values) - count)
        height = min(72, available // count)
        for row in range(count):
            i = row + self.offset
            line = top + row * height
            y = line + height // 3
            color = MINT if i == best else TEXT
            self.text(x, y, str(i), color, self.mono)
            key = next(
                (
                    "+".join(sorted(keys)).upper()
                    for keys, a in mapping.items()
                    if i == a
                ),
                "",
            )
            if key:
                key_width = min(82, max(26, self.small.size(key)[0] + 14))
                rect = pg.Rect(x + 32, y - 10, key_width, 20)
                pg.draw.rect(self.canvas, LINE, rect, border_radius=4)
                self.text(*rect.center, key, TEXT, self.small, "centerx", key_width - 6)
            self.text(right - 132, y, number(values[i]), color, self.mono, "right")
            self.text(
                right,
                y,
                number(gaps[i]),
                MINT if i == best else MUTED,
                self.mono,
                "right",
            )

            # Zero gap is always rightmost. A gap of one scale lands halfway.
            track = line + height * 3 // 4
            pos = x + round(width * scale / (scale + gaps[i]))
            mid = x + width // 2
            pg.draw.line(self.canvas, LINE, (x, track), (right, track), 4)
            pg.draw.line(
                self.canvas,
                MINT if i == best else "#8095b4",
                (x, track),
                (pos, track),
                4,
            )
            pg.draw.line(self.canvas, BG, (mid, track - 3), (mid, track + 3), 2)
            pg.draw.circle(self.canvas, color, (pos, track), 5)
        if count < len(values):
            self.text(
                x,
                bottom - 53,
                f"Scroll   {self.offset + 1}–{self.offset + count} of {len(values)}",
                MUTED,
                self.small,
            )
        self.text(x, bottom - 28, "Midpoint gap", MUTED)
        self.text(right - 91, bottom - 28, number(self.scale), TEXT, self.mono, "right")
        for i, command in enumerate(("-", "+")):
            self.button(
                pg.Rect(right - 74 + i * 40, bottom - 44, 34, 32), command, command
            )

    def draw(
        self,
        frame,
        actor,
        controls,
        episode,
        step,
        score,
        last_return,
        move,
        fps,
        turbo,
        recording,
        recorder,
        error,
    ):
        screen = pg.display.get_surface()
        w, h = screen.get_size()
        self.zoom = min(1, w / 1060, h / 700)
        if self.zoom == 1:
            self.canvas = screen
        else:
            w, h = round(w / self.zoom), round(h / self.zoom)
            self.canvas = pg.Surface((w, h))
        self.buttons.clear()
        self.pointer = tuple(round(v / self.zoom) for v in pg.mouse.get_pos())
        c = self.canvas
        c.fill(BG)
        side = w - 422
        bottom = h - 81
        pg.draw.rect(c, PANEL, (side, 71, 402, bottom - 71), border_radius=12)
        pg.draw.line(c, LINE, (side + 18, 247), (w - 38, 247))
        self.latent(actor, side + 20, 362)
        values, latency_ms = actor.prediction
        self.actions(values, controls.mapping, side + 20, 362, bottom)

        for i, bar in enumerate((10, 17, 24)):
            pg.draw.rect(c, MINT, (21 + 8 * i, 46 - bar, 5, bar), border_radius=2)
        self.text(57, 34, self.env_id, TEXT, self.title, limit=side - 238)
        status = "Paused" if controls.paused else "Playing"
        color = AMBER if controls.paused else MINT
        pg.draw.circle(c, color, (side - 119, 34), 4)
        self.text(side - 106, 34, status, color)
        self.text(
            side, 34, f"Policy {actor.snapshot.snapshot.version}", MUTED, limit=125
        )
        self.button(
            pg.Rect(side + 130, 18, 104, 32),
            f"F3  {actor.device.platform.upper()} {actor.device.id}",
            "f3",
        )
        self.text(w - 106, 34, f"{latency_ms:.2f} ms", MUTED, self.small, "right")
        self.text(w - 20, 34, f"{fps:.1f} fps", TEXT, self.small, "right")

        left = pg.Rect(20, 71, side - 36, bottom - 71)
        pg.draw.rect(c, PANEL, left, border_radius=12)
        for i, (label, value) in enumerate(
            (
                ("Episode", str(episode)),
                ("Step", str(step)),
                ("Return", number(score)),
                ("Last return", number(last_return)),
            )
        ):
            x = left.x + 19 + i * left.width // 4
            self.text(x, 94, label, MUTED, self.small)
            self.text(x, 118, value, MINT if i == 2 else TEXT, self.title)
        view = pg.Rect(left.x, 138, left.width, bottom - 216)
        image = pg.surfarray.make_surface(frame.swapaxes(0, 1))
        dest = image.get_rect().fit(view)
        c.fill("#090c11", view)
        c.blit(pg.transform.scale(image, dest.size), dest)
        if error or recorder.status.startswith("error:"):
            message = f"Policy refresh failed · {error}" if error else recorder.status
            c.fill("#45242b", (view.x, view.y, view.width, 34))
            self.text(view.x + 12, view.y + 17, message, RED, limit=view.width - 24)

        if move is None:
            self.text(39, bottom - 39, "First decision", font=self.title)
            self.text(
                196,
                bottom - 39,
                "Step to compare the chosen Q with its successor.",
                MUTED,
            )
        else:
            label = "Last move"
            if move.terminated:
                label = "Terminal"
            elif move.truncated:
                label = "Truncated"
            fields = [
                (label, f"{'Human' if move.human else 'Actor'}  {move.action}"),
                ("z used", number(move.z[self.coordinate])),
                ("Chosen Q", number(move.q)),
                ("Reward", number(move.reward)),
                ("Bootstrap", number(move.continuation)),
            ]
            if self.gamma is not None:
                fields.append(
                    (f"TD  γ={self.gamma:g}", number(move.residual(self.gamma)))
                )
            for i, (label, value) in enumerate(fields):
                x = left.x + 19 + i * left.width // len(fields)
                self.text(
                    x,
                    bottom - 50,
                    label,
                    MUTED,
                    self.small,
                    limit=left.width // len(fields) - 7,
                )
                self.text(
                    x,
                    bottom - 25,
                    value,
                    AMBER if i == 0 and move.human else TEXT,
                    self.mono,
                )

        y = h - 58
        play = "Play" if controls.paused else "Pause"
        self.button(pg.Rect(20, y, 136, 38), f"Space   {play}", "space", MINT)
        self.button(pg.Rect(164, y, 128, 38), "Enter   Step", "return")
        self.button(
            pg.Rect(300, y, 110, 38), "F4   Turbo", "f4", AMBER if turbo else None
        )
        pg.draw.circle(
            c, RED if recording != Recording.OFF else MUTED, (450, y + 19), 5
        )
        self.text(464, y + 19, "Record", MUTED)
        self.button(
            pg.Rect(526, y, 84, 38),
            "F1   All",
            "f1",
            RED if recording == Recording.ALL else None,
        )
        self.button(
            pg.Rect(618, y, 136, 38),
            "F2   Overrides",
            "f2",
            RED if recording == Recording.OVERRIDES else None,
        )
        drops = recorder.dropped + recorder.failed
        status = recorder.status.split(":")[0]
        self.text(
            771,
            y + 19,
            f"{status}   ·   {drops} dropped",
            RED if drops else MUTED,
            self.small,
        )
        self.button(pg.Rect(w - 108, y, 88, 38), "Esc   Exit", "escape")
        if c is not screen:
            pg.transform.smoothscale(c, screen.get_size(), screen)
        pg.display.flip()
