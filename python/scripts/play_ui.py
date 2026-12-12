"""Pygame controls and readouts for the interactive player."""

from io import BytesIO
from math import isfinite
from statistics import NormalDist, median

import pygame as pg
from zoorkhaneh.collectors.decision import Choice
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
YELLOW = "#ffdb69"
RED = "#ff848c"
NORMAL = NormalDist()


# 24-unit stroke paths keep the controls independent of installed symbol fonts.
ICONS = {
    "play": "M6 3L21 12L6 21Z",
    "pause": "M6 4H9V20H6Z M15 4H18V20H15Z",
    "step": "M4 5L15 12L4 19Z M19 4V20",
    "turbo": "M4 5L11 12L4 19 M13 5L20 12L13 19",
    "exit": "M10 4H4V20H10 M9 12H21 M16 7L21 12L16 17",
    "record": "M3 12A9 9 0 1 0 21 12A9 9 0 1 0 3 12 M9 12A3 3 0 1 0 15 12A3 3 0 1 0 9 12",
    "human": "M8 7A4 4 0 1 0 16 7A4 4 0 1 0 8 7 M4 21V19Q4 14 12 14T20 19V21",
    "actor": "M4 7H20V20H4Z M12 7V3 M10 3H14 M9 12V14 M15 12V14 M2 12V16 M22 12V16",
    "cpu": "M5 5H19V19H5Z M9 9H15V15H9Z M9 2V5 M15 2V5 M9 19V22 M15 19V22 M2 9H5 M2 15H5 M19 9H22 M19 15H22",
    "time": "M4 14A8 8 0 1 0 20 14A8 8 0 1 0 4 14 M12 10V14L15 16 M10 2H14 M18 7L20 5",
    "policy": "M12 2L22 7L12 12L2 7Z M2 12L12 17L22 12 M2 17L12 22L22 17",
    "wave": "M1 12H4C9 12 7 3 12 3S15 12 20 12H23 M3 18H21 M8 18V21 M16 18V21",
    "actions": "M3 5H20 M3 12H13 M3 19H17 M20 3V7 M13 10V14 M17 17V21",
    "history": "M3 11A9 9 0 1 1 5 18 M3 5V11H9 M12 7V12L16 14",
    "edit": "M4 15L16 3L21 8L9 20L3 21Z M13 6L18 11",
}


def load_icon(path):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="21" height="21" viewBox="0 0 24 24">'
        f'<path d="{path}" fill="none" stroke="white" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    return pg.image.load(BytesIO(svg.encode()), "icon.svg")


def quantile(pixel, width):
    # The outermost pixel centers are finite, even when dragging past an end.
    return NORMAL.inv_cdf(min(width - 0.5, max(0.5, pixel)) / width)


def action_color(choice: Choice, action: int):
    if action == choice.override:
        return MINT
    if action == choice.agent:
        return YELLOW
    return None


def number(value):
    if value is None:
        return "—"
    text = f"{value:.5g}"
    return text if len(text) <= 9 else f"{value:.3g}"


def positive_gap(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 < value and isfinite(value) else None


class GapEdit:
    """A selected number on focus. Only a valid committed value changes the plot."""

    def __init__(self, value):
        self.text = "" if value is None else f"{value:.10g}"
        self.cursor = None  # Whole number selected.

    def key(self, event):
        key = event.key
        if key == pg.K_a and event.mod & pg.KMOD_CTRL:
            self.cursor = None
            return
        if key in (pg.K_HOME, pg.K_END, pg.K_LEFT, pg.K_RIGHT):
            if key == pg.K_HOME or (key == pg.K_LEFT and self.cursor is None):
                self.cursor = 0
            elif key == pg.K_END or self.cursor is None:
                self.cursor = len(self.text)
            else:
                self.cursor = min(
                    len(self.text),
                    max(0, self.cursor + (1 if key == pg.K_RIGHT else -1)),
                )
            return

        start, end = (
            (0, len(self.text)) if self.cursor is None else (self.cursor, self.cursor)
        )
        if key in (pg.K_DELETE, pg.K_BACKSPACE):
            if start == end:
                if key == pg.K_BACKSPACE:
                    start = max(0, start - 1)
                else:
                    end += 1
            insert = ""
        elif key == pg.K_v and event.mod & pg.KMOD_CTRL:
            insert = pg.scrap.get_text().strip()
        else:
            insert = event.unicode
            if not insert:
                return
        text = self.text[:start] + insert + self.text[end:]
        if len(text) <= 16 and all(c in "0123456789.eE+-" for c in insert):
            self.text = text
            self.cursor = start + len(insert)


class HUD:
    def __init__(self, env_id, gamma):
        self.env_id = env_id
        self.gamma = gamma
        self.body = pg.font.SysFont("dejavusans,arial", 14)
        self.small = pg.font.SysFont("dejavusans,arial", 12)
        self.title = pg.font.SysFont("dejavusans,arial", 17, bold=True)
        self.mono = pg.font.SysFont("dejavusansmono,couriernew", 15)
        self.icons = {name: load_icon(path) for name, path in ICONS.items()}
        self.buttons = []
        self.sliders = {}
        self.latent_area = pg.Rect(0, 0, 0, 0)
        self.focus: GapEdit | tuple[int, pg.Rect] | None = None
        self.first_z = 0
        self.scale = None
        self.pointer = (0, 0)
        self.offset = 0
        self.zoom = 1

    def commit_gap(self):
        value = positive_gap(self.focus.text)
        if value is not None:
            if self.scale is None or self.focus.text != f"{self.scale:.10g}":
                self.scale = value
            self.focus = None

    def adjust(self, key, actor):
        if key == "f5":
            modes = list(LatentMode)
            actor.select(modes[(modes.index(actor.mode) + 1) % len(modes)])
        else:
            i = next(
                (
                    i
                    for i, rect in self.sliders.items()
                    if rect.collidepoint(self.pointer)
                ),
                self.first_z,
            )
            p = NORMAL.cdf(actor.z[i])
            actor.pin(i, quantile(p * 1000 + (1 if key == "f7" else -1), 1000))

    def handle(self, event, actor, controls):
        if event.type == pg.WINDOWFOCUSLOST:
            self.focus = None
            controls.clear()
        elif event.type == pg.KEYUP:
            controls.key_up(pg.key.name(event.key))
        elif event.type == pg.KEYDOWN:
            if isinstance(self.focus, GapEdit):
                if event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_TAB):
                    self.commit_gap()
                elif event.key == pg.K_ESCAPE:
                    self.focus = None
                else:
                    self.focus.key(event)
                return
            name = pg.key.name(event.key)
            if name in controls.held:
                return
            controls.key_down(name)
            if not any(name in chord for chord in controls.mapping):
                if name in ("f5", "f6", "f7"):
                    self.adjust(name, actor)
                elif name == "tab":
                    controls.clear()
                    self.focus = GapEdit(self.scale)
            return name
        elif event.type == pg.MOUSEWHEEL and self.focus is None:
            if self.latent_area.collidepoint(self.pointer):
                self.first_z = max(0, self.first_z - event.y)
            else:
                self.offset = max(0, self.offset - event.y)
        if event.type not in (pg.MOUSEBUTTONDOWN, pg.MOUSEMOTION, pg.MOUSEBUTTONUP):
            return
        if event.type != pg.MOUSEMOTION and event.button != 1:
            return
        self.pointer = tuple(round(v / self.zoom) for v in event.pos)
        x, y = self.pointer
        if event.type == pg.MOUSEBUTTONDOWN:
            if isinstance(self.focus, GapEdit):
                self.commit_gap()
                self.focus = None
            for rect, command in self.buttons:
                if not rect.collidepoint(x, y):
                    continue
                if isinstance(command, LatentMode):
                    if command != actor.mode:
                        actor.select(command)
                elif command == "gap":
                    controls.clear()
                    self.focus = GapEdit(self.scale)
                elif command == "return":
                    if command not in controls.held:
                        controls.key_down(command)
                        controls.key_up(command)
                else:
                    return command
                return
            for i, rect in self.sliders.items():
                if rect.collidepoint(x, y):
                    self.focus = (i, rect)
                    break
        if isinstance(self.focus, tuple):
            i, rect = self.focus
            actor.pin(i, quantile(x - rect.x, rect.width))
            if event.type == pg.MOUSEBUTTONUP:
                self.focus = None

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

    def icon(self, name, x, y, color=MUTED):
        image = self.icons[name].copy()
        image.fill(color, special_flags=pg.BLEND_RGBA_MULT)
        self.canvas.blit(image, image.get_rect(center=(x, y)))

    def button(
        self, rect, label, command, active=None, *, icon=None, hint=None, tint=TEXT
    ):
        self.buttons.append((rect, command))
        hover = rect.collidepoint(self.pointer)
        if hover and hint:
            self.hint = hint
        pg.draw.rect(
            self.canvas, active or (LINE if hover else "#242d3c"), rect, border_radius=8
        )
        x, y = rect.center
        if icon:
            self.icon(
                icon,
                x - (self.body.size(label)[0] + 8) // 2 if label else x,
                y,
                BG if active else tint,
            )
            x += 14
        if label:
            self.text(x, y, label, BG if active else TEXT, self.body, "centerx")

    def latent(self, actor, x, width, bottom, move):
        z = actor.z
        self.icon("wave", x + 10, 106, VIOLET)
        self.text(
            x + 30,
            106,
            "z" if len(z) == 1 else f"×{len(z)}",
            VIOLET,
            self.body,
            limit=31,
        )
        for i, mode in enumerate(LatentMode):
            rect = pg.Rect(x + 62 + i * 102, 89, 96, 34)
            self.button(
                rect,
                mode.value.title(),
                mode,
                VIOLET if mode == actor.mode else None,
                hint="Cycle sampling mode   ·   F5",
            )

        # Keep at least three action rows even with a long latent vector.
        count = min(len(z), max(1, (bottom - 390) // 62))
        self.first_z = min(self.first_z, len(z) - count)
        pitch = 92 if len(z) == 1 else 62
        divider = 146 + count * pitch
        self.latent_area = pg.Rect(x, 86, width, divider - 86)
        self.sliders.clear()
        if count < len(z):
            rail = pg.Rect(x + width + 10, 137, 3, count * pitch)
            pg.draw.rect(self.canvas, LINE, rail)
            unit = rail.height / len(z)
            pg.draw.rect(
                self.canvas,
                VIOLET,
                (
                    rail.x,
                    rail.y + round(unit * self.first_z),
                    3,
                    max(3, round(unit * count)),
                ),
            )

        for row in range(count):
            i = self.first_z + row
            value = z[i]
            p = NORMAL.cdf(value)
            y = 172 + row * pitch
            label = "z" if len(z) == 1 else f"z{i + 1}"
            self.text(
                x,
                y - 25,
                f"{label}  {value:+.5g}" if 1 < len(z) else f"{value:+.5g}",
                VIOLET,
                self.mono,
            )
            self.text(x + width, y - 25, f"{p:.1%}", MUTED, self.mono, "right")
            rect = pg.Rect(x + 5, y - 13, width - 10, pitch - 26)
            self.sliders[i] = rect
            self.qbar(rect, y, p, row == count - 1)
            if move is not None:
                marker = rect.x + round(NORMAL.cdf(move.z[i]) * rect.width)
                pg.draw.polygon(
                    self.canvas,
                    AMBER,
                    [(marker - 4, y - 13), (marker + 4, y - 13), (marker, y - 8)],
                )
            if rect.collidepoint(self.pointer) and self.focus is None:
                self.hint = "Drag to pin z"
                if move is not None:
                    self.hint += f"   ·   Previous {label}  {number(move.z[i])}"
        return divider

    def qbar(self, rect, y, p, labels):
        left, length = rect.x, rect.width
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
            if labels and 35 <= spacing:
                self.text(tick, y + 28, f"{value:g}", MUTED, self.small, "centerx")
        thumb = left + round(p * length)
        pg.draw.line(self.canvas, LINE, (left, y), (left + length, y), 3)
        pg.draw.line(self.canvas, VIOLET, (left, y), (thumb, y), 3)
        pg.draw.circle(self.canvas, VIOLET, (thumb, y), 9)
        pg.draw.circle(self.canvas, BG, (thumb, y), 4)

    def picks(self, choice, x, y):
        color = action_color(choice, choice.agent)
        self.icon("actor", x, y, color)
        self.text(x + 15, y, str(choice.agent), color, self.mono)
        if choice.override is not None:
            self.icon("human", x + 47, y, MINT)
            self.text(x + 61, y, str(choice.override), MINT, self.mono)

    def actions(self, values, choice, mapping, x, width, divider, bottom):
        gaps = float(values[choice.agent]) - values.astype(float)
        if self.scale is None and gaps.any():
            self.scale = float(median(gaps[gaps != 0]))
        scale = self.scale or 1
        right = x + width
        key_left, q_right = x + 81, right - 120
        y = divider + 31
        self.icon("actions", x + 10, y)
        self.text(x + 30, y, "Actions", font=self.title)
        self.text(q_right, y, "Q", MUTED, self.body, "right")
        self.text(right, y, "Gap", MUTED, self.body, "right")
        top = y + 20
        available = bottom - top - 65
        count = min(len(values), available // 31)
        self.offset = min(self.offset, len(values) - count)
        if count < len(values):
            self.picks(choice, x + 125, y)
            self.text(
                x,
                bottom - 53,
                f"{self.offset + 1}–{self.offset + count} / {len(values)}",
                MUTED,
                self.small,
            )
        height = min(72, available // count)
        for row in range(count):
            i = row + self.offset
            line = top + row * height
            y = line + height // 3
            color = action_color(choice, i)
            if color:
                pg.draw.rect(
                    self.canvas, color, (x - 4, y - 10, 26, 20), border_radius=4
                )
            self.text(x + 9, y, str(i), BG if color else TEXT, self.mono, "centerx")
            if i == choice.agent:
                self.icon("actor", x + 40, y, color)
            if i == choice.override:
                self.icon("human", x + 64, y, color)
            key = next(
                (
                    "+".join(sorted(keys)).upper()
                    for keys, a in mapping.items()
                    if i == a
                ),
                "",
            )
            q = str(values[i])
            if key:
                space = q_right - self.mono.size(q)[0] - 9 - key_left
                key_width = min(space, 62, max(26, self.small.size(key)[0] + 14))
                rect = pg.Rect(key_left, y - 10, key_width, 20)
                pg.draw.rect(self.canvas, LINE, rect, border_radius=4)
                self.text(*rect.center, key, TEXT, self.small, "centerx", key_width - 6)
            # NumPy's shortest round-trip spelling keeps small latent-driven
            # changes visible even when both actions shift by the same amount.
            self.text(q_right, y, q, color or TEXT, self.mono, "right")
            self.text(
                right,
                y,
                f"{gaps[i]:.7g}",
                color or MUTED,
                self.mono,
                "right",
            )

            # Zero gap is always rightmost. A gap of one scale lands halfway.
            track = line + height * 3 // 4
            pos = x + round(width * (scale / (scale + float(gaps[i]))))
            mid = x + width // 2
            pg.draw.line(self.canvas, LINE, (x, track), (right, track), 4)
            pg.draw.line(
                self.canvas,
                color or "#8095b4",
                (x, track),
                (pos, track),
                4,
            )
            pg.draw.line(self.canvas, BG, (mid, track - 3), (mid, track + 3), 2)
            pg.draw.circle(self.canvas, color or TEXT, (pos, track), 5)
        self.midpoint(x, right, bottom)

    def midpoint(self, x, right, bottom):
        self.text(x, bottom - 30, "Midpoint gap", MUTED)
        rect = pg.Rect(right - 190, bottom - 48, 190, 36)
        self.buttons.append((rect, "gap"))
        pg.draw.rect(self.canvas, BG, rect, border_radius=7)
        if not isinstance(self.focus, GapEdit):
            value = "—" if self.scale is None else f"{self.scale:.10g}"
            self.text(rect.x + 12, rect.centery, value, TEXT, self.mono)
            self.icon("edit", right - 19, rect.centery)
            if rect.collidepoint(self.pointer):
                self.hint = "Set the gap at half width   ·   Tab"
        else:
            edit = self.focus
            valid = positive_gap(edit.text) is not None
            color = VIOLET if valid else RED
            pg.draw.rect(self.canvas, color, rect, width=2, border_radius=7)
            x = rect.x + 12
            if edit.cursor is None:
                pg.draw.rect(
                    self.canvas, LINE, (x, rect.y + 6, self.mono.size(edit.text)[0], 24)
                )
            else:
                caret = x + self.mono.size(edit.text[: edit.cursor])[0]
                pg.draw.line(
                    self.canvas, color, (caret, rect.y + 8), (caret, rect.bottom - 8), 2
                )
            self.text(x, rect.centery, edit.text, TEXT, self.mono)
            self.text(
                right,
                bottom - 58,
                "Enter to apply   ·   Esc to cancel"
                if valid
                else "Enter a positive number",
                color,
                self.small,
                "right",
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
        self.hint = None
        divider = self.latent(actor, side + 20, 362, bottom, move)
        pg.draw.line(c, LINE, (side + 18, divider), (w - 38, divider))
        values, latency_ms = actor.prediction
        choice = actor.choose(controls.override)
        self.actions(values, choice, controls.mapping, side + 20, 362, divider, bottom)

        for i, bar in enumerate((10, 17, 24)):
            pg.draw.rect(c, MINT, (21 + 8 * i, 46 - bar, 5, bar), border_radius=2)
        self.text(57, 34, self.env_id, TEXT, self.title, limit=side - 156)
        self.icon("policy", side - 44, 34)
        self.text(
            side - 25,
            34,
            f"v{actor.snapshot.snapshot.version}",
            MUTED,
            self.mono,
            limit=122,
        )
        self.button(
            pg.Rect(side + 110, 17, 104, 34),
            f"{actor.device.platform.upper()} {actor.device.id}",
            "f3",
            icon="cpu",
            hint="Switch inference device   ·   F3",
        )
        self.icon("time", w - 178, 34)
        self.text(w - 94, 34, f"{latency_ms:.2f} ms", MUTED, self.small, "right")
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
            self.icon("history", 49, bottom - 39)
            self.text(70, bottom - 39, "No previous action", MUTED)
        else:
            label = "Last action"
            if move.terminated:
                label = "Terminal"
            elif move.truncated:
                label = "Truncated"
            self.text(39, bottom - 50, label, MUTED, self.small)
            self.picks(move.choice, 49, bottom - 25)
            fields = [
                ("Q taken", number(move.q)),
                ("Reward", number(move.reward)),
                ("Bootstrap", number(move.continuation)),
            ]
            if len(move.z) == 1:
                fields.insert(0, ("z used", number(move.z[0])))
            if self.gamma is not None:
                fields.append(
                    (f"TD  γ={self.gamma:g}", number(move.residual(self.gamma)))
                )
            for i, (label, value) in enumerate(fields, 1):
                x = left.x + 19 + i * left.width // (len(fields) + 1)
                self.text(
                    x,
                    bottom - 50,
                    label,
                    MUTED,
                    self.small,
                    limit=left.width // (len(fields) + 1) - 7,
                )
                self.text(
                    x,
                    bottom - 25,
                    value,
                    AMBER if label == "z used" else TEXT,
                    self.mono,
                )

        self.transport(controls.paused, turbo, recording, recorder)
        if self.hint:
            self.tooltip()
        if c is not screen:
            pg.transform.smoothscale(c, screen.get_size(), screen)
        pg.display.flip()

    def transport(self, paused, turbo, recording, recorder):
        c = self.canvas
        w, h = c.get_size()
        y = h - 60
        self.button(
            pg.Rect(20, y, 72, 40),
            "",
            "space",
            MINT,
            icon="play" if paused else "pause",
            hint="Play   ·   Space" if paused else "Pause   ·   Space",
        )
        self.button(
            pg.Rect(100, y, 52, 40),
            "",
            "return",
            icon="step",
            hint="Step or hold while paused   ·   Enter",
        )
        self.button(
            pg.Rect(160, y, 52, 40),
            "",
            "f4",
            AMBER if turbo else None,
            icon="turbo",
            hint="Turbo   ·   F4",
        )
        pg.draw.line(c, LINE, (232, y + 4), (232, y + 36))
        self.button(
            pg.Rect(253, y, 104, 40),
            "Record",
            "f1",
            RED if recording == Recording.ALL else None,
            icon="record",
            tint=RED,
            hint="Record all steps   ·   F1",
        )
        self.button(
            pg.Rect(365, y, 135, 40),
            "Overrides",
            "f2",
            RED if recording == Recording.OVERRIDES else None,
            icon="human",
            tint=RED,
            hint="Record human overrides   ·   F2",
        )
        drops = recorder.dropped + recorder.failed
        status = recorder.status.split(":")[0]
        if recording != Recording.OFF:
            pg.draw.circle(
                c,
                {"connected": MINT, "error": RED}.get(status, AMBER),
                (518, y + 20),
                4,
            )
            self.text(530, y + 20, status, MUTED, self.small)
        if drops:
            self.text(628, y + 20, f"{drops} dropped", RED, self.small)
        self.button(
            pg.Rect(w - 72, y, 52, 40), "", "escape", icon="exit", hint="Exit   ·   Esc"
        )

    def tooltip(self):
        c = self.canvas
        mx, my = self.pointer
        tip = pg.Rect(0, 0, self.small.size(self.hint)[0] + 22, 32)
        tip.midbottom = (mx, my - 16)
        if tip.top < 4:
            tip.top = my + 22
        tip.clamp_ip(c.get_rect().inflate(-8, -8))
        pg.draw.rect(c, LINE, tip, border_radius=6)
        self.text(*tip.center, self.hint, TEXT, self.small, "centerx")
