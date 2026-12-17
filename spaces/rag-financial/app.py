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
/* Own colors: Gradio's theme variables are not all defined when Spaces renders
   server-side (SSR), and an undefined variable silently removes a border. */
:root { --fq-border: #e2e8f0; --fq-accent: #6366f1; --fq-accent-soft: #eef2ff;
  --fq-card: #ffffff; --fq-muted: #64748b; }
.dark { --fq-border: #334155; --fq-accent: #818cf8; --fq-accent-soft: #272a4d;
  --fq-card: #1e293b; --fq-muted: #94a3b8; }
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] {
  border: 1.5px solid var(--fq-muted) !important; }
/* Room for the Hugging Face badge shown at the top right on *.hf.space. */
#fq-header { display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 44px 2px 4px; }
#fq-header h1 { font-size: 1.65rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
#fq-header p { margin: 4px 0 0; color: var(--fq-muted) !important; font-size: 0.98rem; }
#fq-login { white-space: nowrap; }
.fq-banner { border: 1px solid var(--fq-border) !important; border-left: 4px solid
  var(--fq-accent) !important; border-radius: 10px; padding: 10px 14px; font-size: 0.92rem;
  background: var(--fq-card); }
.fq-banner-ok { border-left-color: #16a34a !important; }
.fq-step { font-size: 0.8rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--fq-muted) !important; margin: 2px 0 6px; }
.fq-status { font-size: 0.9rem; padding: 8px 2px; color: var(--fq-muted) !important; }
.fq-status-ok { color: inherit !important; }
.fq-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  background: #16a34a; margin-right: 8px; vertical-align: middle; }
.fq-muted { color: var(--fq-muted) !important; }
.fq-error { border: 1px solid #dc2626 !important; color: #dc2626 !important; border-radius: 10px;
  padding: 10px 14px; font-size: 0.92rem; }
.fq-empty { border: 1px dashed var(--fq-border) !important; border-radius: 12px;
  padding: 48px 28px; text-align: center; color: var(--fq-muted) !important; }
.fq-empty-title { font-size: 1.1rem; font-weight: 600; color: inherit !important; margin-bottom: 6px; }
.fq-question { font-size: 0.85rem; color: var(--fq-muted) !important; margin-bottom: 8px; }
.fq-answer { font-size: 1.05rem; line-height: 1.6; white-space: pre-wrap;
  border-radius: 12px; padding: 16px 18px; background: var(--fq-card);
  border: 1px solid var(--fq-border) !important; }
.fq-answer-quoted { border-left: 4px solid var(--fq-accent) !important; }
.fq-notice { border: 1px solid var(--fq-border) !important; border-left: 4px solid
  #d97706 !important; border-radius: 10px; padding: 10px 14px; font-size: 0.92rem;
  background: var(--fq-card); margin-bottom: 10px; }
.fq-quote { margin: 0 0 8px; padding: 10px 14px; border-left: 3px solid var(--fq-accent) !important;
  border-radius: 0 10px 10px 0; background: var(--fq-accent-soft); font-size: 0.98rem;
  line-height: 1.5; display: flex; gap: 10px; align-items: flex-start; }
.fq-quote .fq-chip { flex-shrink: 0; }
.fq-check { font-size: 0.85rem; margin-top: 10px; color: #15803d !important; }
.fq-check-warn { color: #b45309 !important; }
.dark .fq-check { color: #4ade80 !important; }
.dark .fq-check-warn { color: #fbbf24 !important; }
.fq-source-text, .fq-answer { overflow-wrap: anywhere; }
.fq-meta { font-size: 0.8rem; color: var(--fq-muted) !important; margin-top: 6px; }
.fq-section { font-size: 0.8rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--fq-muted) !important; margin: 22px 0 8px; }
.fq-source { border: 1px solid var(--fq-border) !important; border-radius: 10px;
  padding: 10px 14px; margin-bottom: 8px; }
.fq-source-head { display: flex; align-items: center; gap: 8px; font-size: 0.88rem; }
.fq-num { display: inline-flex; align-items: center; justify-content: center; width: 20px;
  height: 20px; border-radius: 50%; font-size: 0.75rem; font-weight: 600;
  background: var(--fq-accent-soft); color: var(--fq-accent) !important; }
.fq-chip { margin-left: auto; font-size: 0.75rem; padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--fq-border) !important; color: var(--fq-muted) !important; }
.fq-source-text { font-size: 0.88rem; line-height: 1.5; margin-top: 6px; white-space: pre-wrap; }
.fq-trace { margin-top: 12px; border: 1px solid var(--fq-border) !important;
  border-radius: 10px; padding: 8px 14px; font-size: 0.9rem; }
.fq-trace summary { cursor: pointer; color: var(--fq-muted) !important; font-weight: 600; }
.fq-steps { margin: 10px 0 4px; padding-left: 0; list-style: none; counter-reset: fq; }
.fq-steps li { display: grid; grid-template-columns: 96px 1fr; gap: 10px; padding: 6px 0;
  border-top: 1px solid var(--fq-border) !important; line-height: 1.45; }
.fq-steps li:first-child { border-top: 0 !important; }
.fq-step-name { font-weight: 600; color: var(--fq-accent) !important; }
.fq-code { margin: 8px 0 0; padding: 8px 10px; border-radius: 8px; font-size: 0.82rem;
  background: var(--fq-accent-soft); white-space: pre-wrap; overflow-wrap: anywhere; }
.fq-how { padding: 4px 2px; overflow-x: auto; }
.fq-diagram { width: 100%; min-width: 700px; height: auto; max-width: 880px; display: block;
  margin: 4px 0 10px; }
.fq-d-box { fill: var(--fq-card); stroke: var(--fq-border); stroke-width: 1.2; }
.fq-d-accent { stroke: var(--fq-accent); stroke-width: 1.6; }
.fq-d-title { font-size: 14px; font-weight: 600; text-anchor: middle; fill: currentColor; }
.fq-d-sub { font-size: 11px; text-anchor: middle; fill: var(--fq-muted); }
.fq-d-label { font-size: 12px; font-weight: 600; letter-spacing: 0.06em; fill: var(--fq-muted);
  text-transform: uppercase; }
.fq-d-line { stroke: var(--fq-muted); stroke-width: 1.4; fill: none; }
.fq-d-head { fill: var(--fq-muted); }
#fq-footer { text-align: center; font-size: 0.85rem; color: var(--fq-muted) !important;
  padding: 18px 0 6px; }
#fq-footer a { color: inherit !important; }
"""

THEME = gr.themes.Soft(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
)


def _token(oauth_token: Optional[gr.OAuthToken]) -> Optional[str]:
    return oauth_token.token if oauth_token is not None else None


def _model_hint(provider: str) -> str:
    from filing_qa.config import LLMConfig

    default = backend.key_model(provider) or LLMConfig().model
    return f"Default: {default}"


def _model_hint_update(provider: str):
    return gr.update(placeholder=_model_hint(provider))


def show_signin(profile: Optional[gr.OAuthProfile]) -> str:
    return render.signin_banner(profile.username if profile is not None else None)


async def add_filing(
    pdf_path: Optional[str],
    read_charts: bool,
    provider: str,
    api_key: str,
    model: str,
    request: gr.Request,
    oauth_token: Optional[gr.OAuthToken],
) -> str:
    if not pdf_path:
        return render.status_message("Choose a PDF first, or use the sample report.")
    try:
        outcome = await backend.ingest(
            pdf_path, request.session_hash, provider, api_key, model, read_charts
        )
    except Exception as exc:
        return render.error(backend.friendly_error(exc))
    return render.status(outcome)


async def use_sample(request: gr.Request, oauth_token: Optional[gr.OAuthToken]) -> str:
    return await add_filing(SAMPLE_PDF, False, "", "", "", request, oauth_token)


async def ask(
    question: str,
    provider: str,
    api_key: str,
    model: str,
    request: gr.Request,
    oauth_token: Optional[gr.OAuthToken],
) -> str:
    try:
        result = await backend.ask(
            question, request.session_hash, _token(oauth_token), provider, api_key, model
        )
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

        with gr.Accordion("Use your own API key (optional)", open=False, elem_id="fq-key"):
            with gr.Row(equal_height=False):
                provider = gr.Radio(
                    [("OpenAI", "openai"), ("Gemini", "gemini")],
                    value="openai",
                    label="Provider",
                    scale=1,
                    min_width=200,
                )
                api_key = gr.Textbox(
                    label="API key",
                    type="password",
                    placeholder="sk-… or AIza…",
                    info="Billed to your key, for answers and charts in this tab; never stored "
                    "or logged.",
                    scale=2,
                    min_width=240,
                )
                model = gr.Textbox(
                    label="Model (optional)",
                    placeholder=_model_hint("openai"),
                    max_lines=1,
                    scale=1,
                    min_width=200,
                )
            provider.change(_model_hint_update, inputs=provider, outputs=model)

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=280):
                with gr.Group():
                    gr.HTML('<div class="fq-step">1 · Add a filing</div>')
                    pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath", height=130)
                    charts = gr.Checkbox(
                        label="Read charts and tables",
                        info=f"Uses your API key above: one call per page with charts or tables, "
                        f"at most {backend.max_chart_pages()}.",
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

        with gr.Accordion("How it works", open=False):
            gr.HTML(render.how_it_works())

        gr.HTML(
            f'<div id="fq-footer"><a href="{render.GITHUB_URL}">filing-qa</a> · '
            "open source (MIT) · "
            f'<a href="{render.GITHUB_URL}/blob/main/docs/choose-your-setup.md">Run it on '
            "your own machine</a> · "
            f'<a href="{render.GITHUB_URL}/issues">Report a problem</a><br>'
            "A research prototype: check answers against the filing before relying on them."
            "</div>"
        )

        demo.load(show_signin, inputs=None, outputs=banner)
        add_btn.click(add_filing, inputs=[pdf, charts, provider, api_key, model], outputs=status)
        sample_btn.click(use_sample, inputs=None, outputs=status)
        ask_inputs = [question, provider, api_key, model]
        ask_btn.click(ask, inputs=ask_inputs, outputs=output)
        question.submit(ask, inputs=ask_inputs, outputs=output)
    return demo


demo = create_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(theme=THEME, css=CSS)
