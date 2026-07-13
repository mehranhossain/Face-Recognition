"""Local web UI: upload two photos, see whether MagFace thinks they're the
same person.

    python -m magface.app --checkpoint checkpoints/best.pt

Opens http://127.0.0.1:7860 in your browser. Pass --share only if you
explicitly want a public (anthropic/gradio-hosted) link -- off by default.
"""

import argparse

import gradio as gr

from magface.compare import FaceComparator

comparator = None  # populated in main() before demo.launch()


def run_comparison(image1, image2, threshold):
    if image1 is None or image2 is None:
        return "Upload two images to compare.", None, None, ""

    comparator.threshold = threshold
    try:
        result = comparator.compare(image1, image2)
    except ValueError as exc:
        # raised by FaceComparator when MTCNN finds no face in one of the images
        return f"⚠️ {exc}", None, None, ""

    verdict = "✅ SAME PERSON" if result["match"] else "❌ DIFFERENT PEOPLE"
    details = (
        f"cosine similarity: {result['cosine_similarity']:.3f}  (threshold {threshold:.2f})\n"
        f"quality — image 1: {result['quality1']:.2f}   image 2: {result['quality2']:.2f}\n"
        f"(quality is 0-1; low values mean blur, extreme pose, or occlusion -- treat the "
        f"verdict with caution when either is well under 0.3)"
    )
    return verdict, result["face1"], result["face2"], details


def build_demo(default_threshold):
    with gr.Blocks(title="Face Comparison") as demo:
        gr.Markdown(
            "## Face Comparison\n"
            "Upload two photos to check whether they show the same person. "
            "Each photo is auto-detected and aligned before comparison."
        )
        with gr.Row():
            img1_in = gr.Image(type="pil", label="Image 1", sources=["upload", "webcam", "clipboard"])
            img2_in = gr.Image(type="pil", label="Image 2", sources=["upload", "webcam", "clipboard"])

        threshold_slider = gr.Slider(
            0.0, 1.0, value=default_threshold, step=0.01,
            label="Match threshold (cosine similarity)",
        )
        run_btn = gr.Button("Compare", variant="primary")

        verdict_out = gr.Textbox(label="Result", interactive=False)
        with gr.Row():
            face1_out = gr.Image(type="pil", label="Detected face 1", interactive=False)
            face2_out = gr.Image(type="pil", label="Detected face 2", interactive=False)
        details_out = gr.Textbox(label="Details", interactive=False, lines=3)

        run_btn.click(
            run_comparison,
            inputs=[img1_in, img2_in, threshold_slider],
            outputs=[verdict_out, face1_out, face2_out, details_out],
        )
    return demo


def main():
    global comparator
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--threshold", type=float, default=0.28)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    args = parser.parse_args()

    comparator = FaceComparator(args.checkpoint, align=True, threshold=args.threshold)
    demo = build_demo(args.threshold)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
