"""Shared illustrations: the running signal-times-sensitivity picture, and a narrated code walk."""
from vk.walk import *  # noqa: F403

# colour legend, used in every chapter
SIGNAL = ORANGE_    # instruction signal v (what the rule writes into the residual stream)
GAIN = PINK_        # downstream sensitivity J (how strongly later layers read it)
CONTEXT = TEAL_     # h_none: the context's predictive state without a rule
KEYWORD = PURPLE_   # W_U(X): identity of the forbidden word
OPENR1 = RED_       # hard, low-reward RLVR data
GSM = ACCENT        # solvable RLVR data
BASE = DIM          # baselines and controls


def control_picture(sig: float = 1.0, gain: float = 1.0, width: float = 11.0, tag: str = "") -> VGroup:
    """instruction -> signal v (arrow, length ~ sig) -> sensitivity J (amplifier, size ~ gain) -> effect bar.
    Built in fixed coordinates so Transform between two pictures with other values morphs only what changed."""
    x0 = -width / 2
    rule = VGroup(T("instruction", size=26, color=INK),
                  M("never write X", size=22, color=SIGNAL)).arrange(DOWN, buff=0.15)
    rule.move_to([x0 + 1.25, 0, 0])
    a0 = rule.get_right()[0] + 0.35
    arr = Arrow([a0, 0, 0], [a0 + 0.3 + 2.6 * sig, 0, 0], buff=0, color=SIGNAL, stroke_width=7,
                max_tip_length_to_length_ratio=0.12)
    lab_v = T("signal  v", size=26, color=SIGNAL).next_to(arr, UP, buff=0.2)
    amp_x = a0 + 4.1
    amp = Triangle(color=GAIN, fill_opacity=0.35, stroke_width=4).rotate(-PI / 2).scale(0.25 + 0.75 * gain)
    amp.move_to([amp_x, 0, 0])
    lab_j = T("sensitivity  J", size=26, color=GAIN).move_to([amp_x, 1.25, 0])
    bx = amp_x + 2.4
    h = max(0.03, 2.6 * sig * gain)
    bar = Rectangle(width=0.7, height=h, stroke_width=0, fill_color=INK, fill_opacity=0.85)
    bar.move_to([bx, -1.3, 0], aligned_edge=DOWN)
    floor = Line([bx - 0.6, -1.3, 0], [bx + 0.6, -1.3, 0], stroke_color=DIM, stroke_width=2)
    lab_e = T("effect on output", size=24, color=INK).next_to(floor, DOWN, buff=0.2)
    wire = Line([amp_x + 0.5, 0, 0], [bx - 0.5, 0, 0], stroke_color=DIM, stroke_width=2)
    g = VGroup(rule, arr, lab_v, amp, lab_j, wire, bar, floor, lab_e)
    if tag:
        g.add(T(tag, size=28, color=GOLD).move_to([0, 2.3, 0]))
    g.arr, g.amp, g.bar = arr, amp, bar
    return g


def formula() -> MathTex:
    return Tx(r"\Delta z", r"\;\approx\;", r"J", r"\,", r"v", size=48,
              colors={"J": GAIN, "v": SIGNAL})


def room(area, bottom: float = 0.5):
    """`area` with a strip cut off its bottom, so charts clear the provenance tag in the corner."""
    return area.copy().stretch_to_fit_height(area.height - bottom).align_to(area, UP)


def code_walk(scene, area, src: str, steps, title: str = "", code_frac: float = 0.66, size: int = 22):
    """A code block on the left of `area`; each step = (narration, [line indices], side label, colour).
    The lines are marked and the label appears beside them while the line is spoken. Returns the block."""
    blk = code(src, size=size)
    left = Rectangle(width=area.width * code_frac, height=area.height - (0.7 if title else 0.1))
    left.move_to(area.get_left() + RIGHT * area.width * code_frac / 2 + DOWN * (0.3 if title else 0))
    blk.scale(min((left.width - 0.2) / blk.width, (left.height - 0.2) / blk.height, 1.5))   # grow, but not past ~33 pt
    blk.move_to(left).align_to(left, LEFT)
    head = None
    if title:
        head = T(title, size=24, color=DIM, font=SANS).next_to(blk, UP, buff=0.3).align_to(blk, LEFT)
        scene.play(FadeIn(head), FadeIn(blk, shift=UP * 0.1), run_time=0.7)
    else:
        scene.play(FadeIn(blk, shift=UP * 0.1), run_time=0.7)
    prev = VGroup()
    x_lab = blk.get_right()[0] + 0.45
    room = area.get_right()[0] - x_lab - 0.1
    for line, idxs, label, col in steps:
        with scene.voice(line):
            marks = VGroup(*[blk.mark(i, col, 0.25) for i in idxs])
            lab = para(label, width=24, size=24, color=col)
            if lab.width > room:
                lab.scale_to_fit_width(room)
            y = np.mean([blk.lines[i].get_y() for i in idxs]) if idxs else blk.get_y()
            lab.move_to([x_lab + lab.width / 2, y, 0])
            keep_in_frame(lab, margin=0.3)
            scene.play(FadeOut(prev), FadeIn(marks), FadeIn(lab, shift=LEFT * 0.15), run_time=0.6)
            prev = VGroup(marks, lab)
    return VGroup(blk, *( [head] if head else []), prev)


def novelty_chart(area):
    """Originality scores from the Dec 3, 2026 positioning pass (novelty_chatgpt.md, section table)."""
    names = ["RL need not cut control", "context-dependent patterns", "late-layer mediation",
             "training regime decides", "signal vs sensitivity"]
    vals = [3, 5, 7, 8, 8.5]
    cols = [BASE, BASE, BASE, OPENR1, GAIN]
    g, bars, nums = bar_chart(names, vals, cols, top=10, height=3.0, bar_w=0.9, gap=1.6, fmt="{:g}")
    fit(g, area)
    return g, bars, nums
