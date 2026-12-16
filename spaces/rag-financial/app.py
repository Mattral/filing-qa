"""Filing Q&A: Hugging Face Space for the filing-qa package.

A thin interface over filing_qa (https://github.com/Mattral/filing-qa); the logic lives in
space_backend.py and the package itself. Visitors sign in with Hugging Face, and answers are
billed to their own Inference Providers credits.
"""

from pathlib import Path
from typing import Optional

import gradio as gr

import space_backend as backend
import space_render as render

SAMPLE_PDF = str(Path(__file__).parent / "examples" / "example_corp_quarterly_report.pdf")
EXAMPLE_QUESTIONS = [
    "What was operating cash flow in the third quarter?",
    "How much were capital expenditures?",
    "How did total revenues change from last year?",
]

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
#fq-header { display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 8px 2px 4px; }
#fq-header h1 { font-size: 1.65rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
#fq-header p { margin: 4px 0 0; color: var(--body-text-color-subdued); font-size: 0.98rem; }
#fq-login { white-space: nowrap; }
.fq-banner { border: 1px solid var(--border-color-primary); border-left: 4px solid
  var(--color-accent); border-radius: 10px; padding: 10px 14px; font-size: 0.92rem;
  background: var(--block-background-fill); }
.fq-banner-ok { border-left-color: #16a34a; }
.fq-step { font-size: 0.8rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--body-text-color-subdued); margin: 2px 0 6px; }
.fq-status { font-size: 0.9rem; padding: 8px 2px; color: var(--body-text-color-subdued); }
.fq-status-ok { color: var(--body-text-color); }
.fq-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: #16a34a; margin-right: 8px; vertical-align: middle; }
.fq-muted { color: var(--body-text-color-subdued); }
.fq-error { border: 1px solid #dc2626; color: #dc2626; border-radius: 10px;
  padding: 10px 14px; font-size: 0.92rem; }
.fq-empty { border: 1px dashed var(--border-color-primary); border-radius: 12px;
  padding: 48px 28px; text-align: center; color: var(--body-text-color-subdued); }
.fq-empty-title { font-size: 1.1rem; font-weight: 600; color: var(--body-text-color);
  margin-bottom: 6px; }
.fq-question { font-size: 0.85rem; color: var(--body-text-color-subdued); margin-bottom: 8px; }
.fq-answer { font-size: 1.05rem; line-height: 1.6; white-space: pre-wrap;
  border-radius: 12px; padding: 16px 18px; background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary); }
.fq-answer-locked { font-size: 0.95rem; color: var(--body-text-color-subdued); }
.fq-check { font-size: 0.85rem; margin-top: 10px; color: #15803d; }
.fq-check-warn { color: #b45309; }
.dark .fq-check { color: #4ade80; }
.dark .fq-check-warn { color: #fbbf24; }
.fq-source-text, .fq-answer { overflow-wrap: anywhere; }
.fq-meta { font-size: 0.8rem; color: var(--body-text-color-subdued); margin-top: 6px; }
.fq-section { font-size: 0.8rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--body-text-color-subdued); margin: 22px 0 8px; }
.fq-source { border: 1px solid var(--border-color-primary); border-radius: 10px;
  padding: 10px 14px; margin-bottom: 8px; }
.fq-source-head { display: flex; align-items: center; gap: 8px; font-size: 0.88rem; }
.fq-num { display: inline-flex; align-items: center; justify-content: center; width: 20px;
  height: 20px; border-radius: 50%; font-size: 0.75rem; font-weight: 600;
  background: var(--color-accent-soft); color: var(--color-accent); }
.fq-chip { margin-left: auto; font-size: 0.75rem; padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); }
.fq-source-text { font-size: 0.88rem; line-height: 1.5; margin-top: 6px; white-space: pre-wrap;
  color: var(--body-text-color); }
#fq-footer { text-align: center; font-size: 0.85rem; color: var(--body-text-color-subdued);
  padding: 18px 0 6px; }
#fq-footer a { color: inherit; }
"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
)


def _token(oauth_token: Optional[gr.OAuthToken]) -> Optional[str]:
    return oauth_token.token if oauth_token is not None else None


def show_signin(profile: Optional[gr.OAuthProfile]) -> str:
    return render.signin_banner(profile.username if profile is not None else None)


async def add_filing(
    pdf_path: Optional[str],
    describe_charts: bool,
    request: gr.Request,
    oauth_token: Optional[gr.OAuthToken],
) -> str:
    if not pdf_path:
        return render.status_message("Choose a PDF first, or use the sample report.")
    try:
        outcome = await backend.ingest(
            pdf_path, request.session_hash, _token(oauth_token), describe_charts
        )
    except Exception as exc:
        return render.error(backend.friendly_error(exc))
    return render.status(outcome)


async def use_sample(request: gr.Request, oauth_token: Optional[gr.OAuthToken]) -> str:
    return await add_filing(SAMPLE_PDF, False, request, oauth_token)


async def ask(question: str, request: gr.Request, oauth_token: Optional[gr.OAuthToken]) -> str:
    try:
        result = await backend.ask(question, request.session_hash, _token(oauth_token))
    except Exception as exc:
        return render.error(backend.friendly_error(exc))
    return render.answer(result)


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="Filing Q&A") as demo:
        with gr.Row(elem_id="fq-header", equal_height=True):
            with gr.Column(scale=5):
                gr.HTML(
                    "<div><h1>Filing Q&amp;A</h1><p>Ask a question about a 10-K, 10-Q or "
                    "earnings report. Answers cite the passages and pages they use.</p></div>"
                )
            with gr.Column(scale=1, min_width=240):
                gr.LoginButton(elem_id="fq-login", size="md")
        banner = gr.HTML(render.signin_banner(None))

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=280):
                with gr.Group():
                    gr.HTML('<div class="fq-step">1 · Add a filing</div>')
                    pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath", height=130)
                    charts = gr.Checkbox(
                        label="Also describe charts",
                        info="Needs sign-in. One vision-model call per image.",
                        value=False,
                    )
                    with gr.Row():
                        add_btn = gr.Button("Index filing", variant="primary")
                        sample_btn = gr.Button("Use sample report", variant="secondary")
                status = gr.HTML(render.status_message("No filing yet."))

                with gr.Group():
                    gr.HTML('<div class="fq-step">2 · Ask a question</div>')
                    question = gr.Textbox(
                        label="Question",
                        placeholder="What was operating cash flow in the third quarter?",
                        lines=2,
                    )
                    ask_btn = gr.Button("Ask", variant="primary")
                gr.Examples(EXAMPLE_QUESTIONS, inputs=question, label="Examples")

            with gr.Column(scale=6, min_width=280):
                output = gr.HTML(render.empty_answer())

        gr.HTML(
            f'<div id="fq-footer">Built on <a href="{render.GITHUB_URL}">filing-qa</a>, '
            "open source (MIT) · "
            f'<a href="{render.GITHUB_URL}/blob/main/docs/choose-your-setup.md">Run it on '
            "your own machine</a> · "
            f'<a href="{render.GITHUB_URL}/issues">Report a problem</a><br>'
            "A research prototype: check answers against the filing before relying on them."
            "</div>"
        )

        demo.load(show_signin, inputs=None, outputs=banner)
        add_btn.click(add_filing, inputs=[pdf, charts], outputs=status)
        sample_btn.click(use_sample, inputs=None, outputs=status)
        ask_btn.click(ask, inputs=question, outputs=output)
        question.submit(ask, inputs=question, outputs=output)
    return demo


demo = create_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(theme=THEME, css=CSS)
