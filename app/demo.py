"""Local Gradio demo for T3 hi-en (D63).

Run with::

    uv run python app/demo.py            # auto device
    uv run python app/demo.py --device cpu
    uv run python app/demo.py --device auto --port 7860 --no-browser

Tab 1 scores five systems (``bm25_mt``, ``w2v``, ``ft``, LaBSE, mE5) over the
existing 10,240-paragraph T3 pool; Tab 2 browses the labelled failure taxonomy.
All logic lives in :mod:`app.demo_core` so the parity check and the tests exercise
the same code.  Nothing under ``results/``, ``data/vectors/`` or the evaluation
translation TSVs is written (D63).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import demo_core  # noqa: E402

CSS = """
.demo-cell {font-size: 13px; border: 1px solid #ddd; border-radius: 8px; padding: 8px; height: 100%;}
.demo-head {display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px;}
.demo-rank {font-size: 12px; color: #8a4b00; font-weight: 600;}
.demo-list {padding-left: 0; list-style: none; margin: 0;}
.demo-list li {border-bottom: 1px solid #eee; padding: 6px 0;}
.demo-gold {background: #fff6d5; border-left: 3px solid #d4a017; padding-left: 6px;}
.demo-pos {display: inline-block; width: 1.2em; font-weight: 700;}
.demo-pid {font-family: monospace; margin-left: 4px;}
.demo-score {float: right; color: #555; font-variant-numeric: tabular-nums;}
.demo-gold-tag {color: #8a4b00; font-size: 11px; font-weight: 700; margin-left: 6px;}
.demo-text, .demo-list details p {color: #333; margin: 4px 0 0 0;}
.demo-list summary {cursor: pointer; color: #333;}
.demo-message p {color: #8a1f1f;}
.demo-panel {font-size: 13px; padding: 6px 0;}
.demo-source {color: #666; font-size: 12px;}
.demo-warn {color: #8a1f1f;}
.demo-status {color: #666; font-size: 12px; padding-top: 4px;}
.demo-detail dt {font-weight: 700; margin-top: 8px;}
.demo-detail dd {margin: 2px 0 0 0; white-space: pre-wrap;}
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the demo's command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu"),
        default="auto",
        help=(
            "encoder placement: 'auto' uses CUDA when available and retries a failed "
            "model on CPU; 'cpu' pins every encoder to the CPU from the start "
            "(the 6 GB card may not hold LaBSE, mE5 and NLLB at once)"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="server name (default: loopback only)")
    parser.add_argument("--port", type=int, default=7860, help="server port")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def build_demo(demo: demo_core.RetrievalDemo, taxonomy: demo_core.TaxonomyTable):
    """Wire the loaded demo to Gradio components."""
    import gradio as gr

    questions = demo.data.questions
    choices = [
        (f"{question.question_hi[:70]}" + ("…" if len(question.question_hi) > 70 else ""), question.qid)
        for question in questions
    ]
    choices_by_value = {qid: label for label, qid in choices}

    def run(qid, text, translate):
        query = demo_core.resolve_question(qid, text, demo.questions_by_qid)
        if not query.text.strip():
            gr.Warning("Type a Hindi question or pick one from the list.")
        response = demo.search(query, translate=bool(translate))
        cells = [
            demo_core.render_system(response.results[system], demo.pool)
            if system in response.results
            else ""
            for system in demo_core.SYSTEMS
        ]
        return (*cells, demo_core.render_translations(response), demo_core.render_status(
            response, cpu_pinned=demo.cpu_pinned
        ))

    def run_selected(qid, text, translate):
        """Score the selected dataset question, ignoring a stale textbox.

        The dropdown and the textbox are two ways to choose a question, so a
        dropdown change replaces the textbox and scores that question directly.
        Scoring the old textbox instead would silently turn a dataset question
        into a gold-less typed query.
        """
        selected = demo.questions_by_qid.get(qid or "")
        text_value = "" if selected is None else selected.question_hi
        return (text_value, *run(qid, text_value, translate))

    # ---- Tab 2 wiring -----------------------------------------------------
    table = taxonomy.frame
    filters = demo_core.taxonomy_choices(taxonomy)

    def apply_filters(system, task, label):
        selected = demo_core.filter_taxonomy(
            table, system=system or "all", task=task or "all", label=label or "all"
        )
        return demo_core.taxonomy_table_frame(selected)

    def show_detail(system, task, label, evt: gr.SelectData = None):
        selected = demo_core.filter_taxonomy(
            table, system=system or "all", task=task or "all", label=label or "all"
        )
        index = None if evt is None else evt.index
        if index is None:
            return "<div class='demo-panel'>Select a row to read the full text.</div>"
        row_index = index[0] if isinstance(index, (list, tuple)) else index
        try:
            row_index = int(row_index)
        except (TypeError, ValueError):
            return "<div class='demo-panel'>Select a row to read the full text.</div>"
        if not (0 <= row_index < len(selected)):
            return "<div class='demo-panel'>Select a row to read the full text.</div>"
        return demo_core.taxonomy_detail_html(selected, selected.iloc[row_index]["item_id"])

    with gr.Blocks(title="T3 hi-en retrieval demo") as app:
        gr.Markdown(
            "### Hindi question → English paragraph retrieval (T3, XQuAD)\n"
            "Five systems over the same 10,240-paragraph pool. "
            "This is an inspection tool: it reads the frozen vectors and caches and "
            "never writes an evaluation result (D63)."
        )
        with gr.Tabs():
            with gr.Tab("Retrieval explorer"):
                with gr.Row():
                    with gr.Column(scale=3):
                        question = gr.Dropdown(
                            choices=choices,
                            value=questions[0].qid,
                            label="XQuAD question (1,190)",
                            filterable=True,
                        )
                        load = gr.Button("Load selected question")
                    with gr.Column(scale=5):
                        text = gr.Textbox(
                            label="Hindi question",
                            value=questions[0].question_hi,
                            placeholder="Pick a question, or type your own Hindi question (no gold)",
                            lines=2,
                        )
                    with gr.Column(scale=2):
                        translate = gr.Checkbox(
                            label="Translate query first",
                            value=False,
                            info="NLLB-600M translate-test; post-hoc, not the frozen comparison",
                        )
                        run_button = gr.Button("Search", variant="primary")

                cells = {}
                with gr.Row():
                    for system in demo_core.SYSTEMS:
                        with gr.Column():
                            cells[system] = gr.HTML(
                                f"<div class='demo-cell demo-message'><b>{system}</b></div>"
                            )
                translation_panel = gr.HTML()
                status_line = gr.HTML()
                gr.Markdown(
                    "<sub>Top 5 per system; the gold paragraph is highlighted and its rank shown "
                    "for XQuAD questions. Typed questions have no gold. "
                    "With the toggle off, w2v/ft map the Hindi query into the English space with "
                    "the hi→en Procrustes map and bm25_mt uses opus-mt; with it on, every system "
                    "scores the NLLB-600M translation with no mapping (D63: post-hoc).</sub>"
                )

            with gr.Tab("Failure browser"):
                gr.Markdown(
                    "Labelled failures from the RQ2 taxonomy (S43-S45). "
                    f"{demo_core.taxonomy_summary(taxonomy)}"
                )
                if taxonomy.missing_files:
                    gr.Warning("Missing taxonomy files: " + ", ".join(taxonomy.missing_files))
                with gr.Row():
                    system_filter = gr.Dropdown(
                        choices=filters["system"], value="all", label="System"
                    )
                    task_filter = gr.Dropdown(
                        choices=filters["task"], value="all", label="Task"
                    )
                    label_filter = gr.Dropdown(
                        choices=filters["label"], value="all", label="Primary label"
                    )
                table_view = gr.Dataframe(
                    value=demo_core.taxonomy_table_frame(table),
                    interactive=False,
                    wrap=True,
                    label="Failures (text truncated; select a row for the full text)",
                )
                detail = gr.HTML("<div class='demo-panel'>Select a row to read the full text.</div>")
                gr.Markdown(
                    "<sub>Read-only. Labels assigned against the fixed codebook; "
                    "the kappa 0.444 is a reproducibility check on the codebook.</sub>"
                )

        # A dropdown change must replace the textbox and score that question;
        # scoring the leftover text would turn a dataset question into a
        # gold-less typed query and leave the previous results on screen.
        for trigger in (question.change, load.click):
            trigger(
                run_selected,
                inputs=[question, text, translate],
                outputs=[text, *cells.values(), translation_panel, status_line],
            )
        for trigger in (run_button.click, text.submit):
            trigger(
                run,
                inputs=[question, text, translate],
                outputs=[*cells.values(), translation_panel, status_line],
            )
        translate.change(
            run, inputs=[question, text, translate], outputs=[*cells.values(), translation_panel, status_line]
        )

        for control in (system_filter, task_filter, label_filter):
            control.change(
                apply_filters,
                inputs=[system_filter, task_filter, label_filter],
                outputs=[table_view],
            )
        table_view.select(
            show_detail,
            inputs=[system_filter, task_filter, label_filter],
            outputs=[detail],
        )

    return app


def main(argv: list[str] | None = None) -> int:
    """Load the demo and serve it."""
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")
    import gradio as gr

    demo = demo_core.RetrievalDemo.load(device=args.device)
    taxonomy = demo_core.load_taxonomy()
    app = build_demo(demo, taxonomy)
    app.queue()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        show_error=True,
        css=CSS,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
