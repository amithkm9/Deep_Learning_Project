"""The LearnSign quiz app (Gradio) for the 6 signs.

Learn tab: choose a sign; its LearnSign video plays next to your webcam; record yourself and get feedback.
Quiz tab : the signs in random order, no video unless you get one wrong; the score is shown at the end.

The quiz logic (judge, new_quiz, quiz_answer, ...) is plain functions on a dict, so it can be tested
without a browser; build_app only wires them to the page.
"""

import re
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from slr import collect as C
from slr import features as F
from slr import webcam

NORM = "wrist"  # the app model's input: one hand, normalized to its wrist (Part 2)
MIN_HAND_FRAMES = 10  # fewer frames with a hand than this = "no hand seen"

TIPS = {
    "one": "Point your **index finger** up. Fold the other fingers, thumb over them.",
    "two": "**Index and middle finger** up in a V. Fold the ring and little finger.",
    "three": "**Thumb, index and middle finger** up. Fold the ring and little finger.",
    "a": "Make a **fist**, with your thumb against the side of your index finger.",
    "b": "**Flat hand**, fingers together and pointing up. Fold your thumb across your palm.",
    "c": "Curve your fingers and thumb into the shape of the letter **C**.",
}
RECORD_SECONDS = 3  # recording stops by itself after this long
HOW_TO_RECORD = (
    f"Press **record** and show the sign, holding it still: it stops by itself after {RECORD_SECONDS} seconds."
)

THEME = gr.themes.Soft(primary_hue="violet")  # LearnSign's lavender
VIDEO_HEIGHT = "52vh"  # both videos side by side fit a laptop screen with the controls
CSS = """
.sign-prompt {text-align: center; font-size: 6rem; font-weight: 800; line-height: 1.1; padding: 1rem 0;}
.sign-prompt span {display: block; font-size: 1.3rem; font-weight: 500; opacity: 0.7;}
.banner {font-size: 1.5rem; font-weight: 600; padding: 1rem 1.25rem; border-radius: 12px; line-height: 1.4;}
.banner small {display: block; font-size: 1rem; font-weight: 400; opacity: 0.9;}
.banner b {color: inherit;}
.banner-correct {background: #16a34a; color: #ffffff; box-shadow: 0 0 24px rgba(22, 163, 74, 0.55);}
.banner-wrong {background: #dc2626; color: #ffffff; box-shadow: 0 0 24px rgba(220, 38, 38, 0.5);}
.banner-unsure {background: #f59e0b; color: #1a1a1a;}
.banner-no_hand, .banner-finished {background: #475569; color: #ffffff;}
.recording {outline: 5px solid #dc2626; outline-offset: -5px; border-radius: 12px; position: relative;}
.recording::after {content: "● Recording " attr(data-left); position: absolute; top: 12px; left: 50%;
  transform: translateX(-50%); background: #dc2626; color: #ffffff; font-weight: 700; font-size: 1.3rem;
  padding: 0.3rem 0.9rem; border-radius: 999px; z-index: 10; pointer-events: none;}
"""


def label(sign: str) -> str:
    return sign.upper()


def result_html(status: str, message: str) -> str:
    """A judge() / quiz_answer() message as a coloured banner: green correct, red wrong, amber unsure, grey no hand."""
    if not message:
        return ""
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", message)
    body = re.sub(r" ?\*\((.+?)\)\*", r"<small>(\1)</small>", body)
    return f"<div class='banner banner-{status}'>{body}</div>"


# ---------------------------------------------------------------- recognition


@torch.no_grad()
def predict_probs(model, clip: np.ndarray) -> np.ndarray | None:
    """Webcam clip (T, 51, 3) -> probabilities of the 6 signs (order C.SIGNS), or None when no hand was seen.

    Exactly the training preprocessing: the hand seen in more frames -> normalize -> 30 frames -> features.
    """
    hand = C.dominant_hand(clip)
    if len(hand) < MIN_HAND_FRAMES:
        return None
    x = F.clip_to_input(F.normalize(hand, NORM), use_pose=False)
    logits, _ = model(torch.from_numpy(x)[None])
    return torch.softmax(logits[0], 0).numpy()


def make_recogniser(model, holistic):
    """video file -> probabilities or None, for build_app."""

    def recognise(video_path) -> np.ndarray | None:
        frames = webcam.read_video(video_path)
        if not frames:
            return None
        return predict_probs(model, webcam.frames_to_clip(frames, holistic))

    return recognise


def judge(target: str, probs: np.ndarray | None, min_conf: float) -> tuple[str, str]:
    """-> (status, message). status: "no_hand", "unsure" (right sign, low confidence), "correct" or "wrong"."""
    if probs is None:
        return "no_hand", "✋ No hand found: keep your hand in view while it records."
    best = int(np.argmax(probs))
    sign, conf = C.SIGNS[best], float(probs[best])
    if sign == target and conf >= min_conf:
        return "correct", f"✅ Correct! **{label(target)}** ({conf:.0%} sure)"
    if sign == target:
        return (
            "unsure",
            f"🤔 Almost: probably **{label(target)}**, but only {conf:.0%} sure. Try again, a bit clearer.",
        )
    top = ", ".join(
        f"{label(C.SIGNS[i])} {probs[i]:.0%}" for i in np.argsort(-probs)[:3]
    )
    return (
        "wrong",
        f"❌ That looked like **{label(sign)}** ({conf:.0%}). Top guesses: {top}",
    )


# ---------------------------------------------------------------- quiz state (a plain dict)


def new_quiz(n_questions: int, seed=None) -> dict:
    """Every sign once per round of 6, shuffled, never the same sign twice in a row."""
    rng = np.random.default_rng(seed)
    order: list[str] = []
    while len(order) < n_questions:
        block = [str(s) for s in rng.permutation(C.SIGNS)]
        if order and block[0] == order[-1]:
            block.reverse()
        order += block
    return {
        "order": order[:n_questions],
        "i": 0,
        "score": 0,
        "scored": False,
        "missed": [],
    }


def finished(state: dict) -> bool:
    return state["i"] >= len(state["order"])


def current(state: dict) -> str | None:
    return None if finished(state) else state["order"][state["i"]]


def quiz_answer(state: dict, probs, min_conf: float) -> tuple[dict, str, str]:
    """Judge an attempt. The first clear attempt (correct or wrong) is the scored one; later ones are practice.

    "No hand" and "unsure" attempts are not scored: the player simply tries again.
    Returns (new state, message, status).
    """
    if finished(state):
        return state, "The quiz is over: press **Start again**.", "finished"
    target = state["order"][state["i"]]
    status, message = judge(target, probs, min_conf)
    if status not in ("correct", "wrong"):
        return state, message, status
    if state["scored"]:
        return state, message + " *(practice: only the first try counts)*", status
    state = {**state, "scored": True}
    if status == "correct":
        state["score"] += 1
    else:
        state["missed"] = state["missed"] + [target]
    return state, message, status


def quiz_reveal(state: dict) -> dict:
    """'Show me how' before answering gives up the point for this sign."""
    if finished(state) or state["scored"]:
        return state
    return {**state, "scored": True, "missed": state["missed"] + [current(state)]}


def quiz_next(state: dict) -> dict:
    """Skipping a sign without answering counts as missed."""
    if finished(state):
        return state
    if not state["scored"]:
        state = quiz_reveal(state)
    return {**state, "i": state["i"] + 1, "scored": False}


def progress_text(state: dict) -> str:
    n = len(state["order"])
    if not finished(state):
        return f"### Sign {state['i'] + 1} of {n} · Score {state['score']}"
    missed = sorted(set(state["missed"]), key=C.SIGNS.index)
    advice = (
        f" Practise **{', '.join(label(s) for s in missed)}** in the Learn tab."
        if missed
        else " Perfect! 🎉"
    )
    return f"### Finished: {state['score']} / {n}.{advice}"


def prompt_html(state: dict) -> str:
    if finished(state):
        return f"<div class='sign-prompt'><span>Your score</span>{state['score']} / {len(state['order'])}</div>"
    return f"<div class='sign-prompt'><span>Show me</span>{label(state['order'][state['i']])}</div>"


# ---------------------------------------------------------------- the page


def _webcam(label_text: str, elem_id: str) -> gr.Video:
    cam = gr.Video(
        sources=["webcam"],
        webcam_options=gr.WebcamOptions(mirror=True),
        include_audio=False,
        label=label_text,
        height=VIDEO_HEIGHT,
        elem_id=elem_id,
    )
    # Gradio has no recording time limit, so the browser presses stop itself after RECORD_SECONDS
    # (while recording, the capture button's icon has the title "stop recording").
    cam.start_recording(
        None,
        js=f"""() => {{
            const root = document.getElementById("{elem_id}");
            let left = {RECORD_SECONDS};
            root.classList.add("recording");
            root.dataset.left = left;
            const tick = setInterval(() => {{
                left -= 1;
                root.dataset.left = left;
                if (left > 0) return;
                clearInterval(tick);
                root.classList.remove("recording");
                const stop = root.querySelector('button.capture-button:has([title="stop recording"])');
                if (stop) stop.click();
            }}, 1000);
        }}""",
    )
    return cam


def _tip(sign: str) -> str:
    return f"**{label(sign)}:** {TIPS[sign]}\n\n{HOW_TO_RECORD}"


def build_app(
    recognise, videos: dict, n_questions: int = 6, min_conf: float = 0.5
) -> gr.Blocks:
    """recognise: video file -> probabilities or None (make_recogniser). videos: sign -> reference video file."""
    videos = {s: str(p) for s, p in videos.items()}
    first = C.SIGNS[0]

    with gr.Blocks(title="LearnSign quiz", fill_width=True) as app:
        gr.Markdown("# 🤟 LearnSign: one, two, three, A, B, C")
        with gr.Tabs():
            # ---------------- learn: reference video beside the webcam
            with gr.Tab("1 · Learn"):
                sign = gr.Radio(
                    [(label(s), s) for s in C.SIGNS], value=first, label="Choose a sign"
                )
                with gr.Row(equal_height=True):
                    with gr.Column():
                        ref = gr.Video(
                            value=videos[first],
                            label="How to sign it",
                            autoplay=True,
                            loop=True,
                            interactive=False,
                            height=VIDEO_HEIGHT,
                        )
                        tip = gr.Markdown(_tip(first))
                    with gr.Column():
                        cam = _webcam("You: press record and sign", "learn-cam")
                        result = gr.HTML()

                sign.change(
                    lambda s: (videos[s], _tip(s), None, ""),
                    sign,
                    [ref, tip, cam, result],
                )
                cam.change(
                    lambda path, s: (
                        ""
                        if path is None
                        else result_html(*judge(s, recognise(path), min_conf))
                    ),
                    [cam, sign],
                    result,
                )

            # ---------------- quiz: random signs, score
            with gr.Tab("2 · Quiz"):
                state = gr.State()
                progress = gr.Markdown()
                with gr.Row(equal_height=True):
                    with gr.Column():
                        prompt = gr.HTML()
                        hint = gr.Video(
                            label="Here's how",
                            autoplay=True,
                            loop=True,
                            interactive=False,
                            height="36vh",
                            visible=False,
                        )
                    with gr.Column():
                        qcam = _webcam("You: press record and sign", "quiz-cam")
                        qresult = gr.HTML()
                with gr.Row():
                    show_btn = gr.Button("Show me how (no point)")
                    next_btn = gr.Button("Next sign ▶", variant="primary")
                    restart_btn = gr.Button("Start again ↺")

        def view(s):
            """Everything on the quiz page for a new question: clear webcam, result and hint."""
            return (
                s,
                progress_text(s),
                prompt_html(s),
                gr.update(value=None, visible=False),
                None,
                "",
            )

        def answer(path, s):
            if path is None:  # the webcam was cleared by view(), not a recording
                return s, gr.update(), gr.update(), gr.update()
            s, message, status = quiz_answer(s, recognise(path), min_conf)
            show = (
                gr.update(value=videos[current(s)], visible=True)
                if status == "wrong"
                else gr.update()
            )
            return s, progress_text(s), show, result_html(status, message)

        def reveal(s):
            s = quiz_reveal(s)
            target = current(s)
            return (
                s,
                progress_text(s),
                gr.update(value=videos[target], visible=True)
                if target
                else gr.update(),
            )

        page = [state, progress, prompt, hint, qcam, qresult]
        next_btn.click(lambda s: view(quiz_next(s)), state, page)
        restart_btn.click(lambda: view(new_quiz(n_questions)), None, page)
        app.load(lambda: view(new_quiz(n_questions)), None, page)
        qcam.change(answer, [qcam, state], [state, progress, hint, qresult])
        show_btn.click(reveal, state, [state, progress, hint])
    return app


def launch(app: gr.Blocks, videos: dict, **kwargs):
    """Open the app in its own browser tab (full screen, not squeezed into the notebook)."""
    return app.launch(
        theme=THEME,
        css=CSS,
        allowed_paths=sorted({str(Path(p).parent) for p in videos.values()}),
        inbrowser=True,
        inline=False,
        **kwargs,
    )
