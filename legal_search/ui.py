from html import escape

import gradio as gr

from .graph import build_graph


graph = build_graph()


def render_sources(items: list[dict], source_type: str) -> str:
    if not items:
        return "<p>Sonuç bulunamadı.</p>"

    cards = []

    for number, item in enumerate(items, start=1):
        citation = escape(str(item["citation"]))
        text = item.get("text") or item.get("preview") or ""
        text_html = (
            f'<p class="source-text">{escape(str(text))}</p>'
            if text else ""
        )

        cards.append(f"""
            <article class="source-card">
                <div class="source-label">
                    {source_type} · {number}
                </div>
                <h3>{citation}</h3>
                {text_html}
            </article>
        """)

    return '<div class="source-list">' + "".join(cards) + "</div>"


def run_search(question: str, top_k: int):
    if not question.strip():
        raise gr.Error("Lütfen İngilizce bir soru yaz.")

    result = graph.invoke({
        "question": question.strip(),
        "top_k": int(top_k),
    })

    return (
        render_sources(result["laws"], "Kanun"),
        render_sources(result["courts"], "Mahkeme kararı"),
        result["query_de"],
    )


CSS = """
.gradio-container {
    max-width: 1050px !important;
    margin: auto;
}

.source-list {
    display: grid;
    gap: 12px;
}

.source-card {
    border: 1px solid var(--border-color-primary, #d1d5db);
    background: var(--block-background-fill, #ffffff);
    border-radius: 12px;
    padding: 18px;
}

.source-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--body-text-color-subdued, #6b7280);
    margin-bottom: 8px;
}

.source-card h3 {
    font-size: 17px;
    margin: 0;
    color: var(--body-text-color, #111827);
}

.source-text {
    margin: 12px 0 0;
    line-height: 1.65;
    white-space: pre-wrap;
    color: var(--body-text-color, #111827);
}
"""


with gr.Blocks(title="Legal Search") as demo:
    gr.Markdown("# Legal Search")
    gr.Markdown("İsviçre kanunlarında ve mahkeme kararlarında ara.")

    question = gr.Textbox(
        label="Sorunuz",
        placeholder="İngilizce hukuk sorunuzu yazın…",
        lines=4,
    )

    with gr.Row():
        top_k = gr.Slider(
            minimum=1,
            maximum=20,
            value=5,
            step=1,
            label="Her kaynak türünden sonuç sayısı",
            scale=4,
        )

        search_button = gr.Button(
            "Kaynakları bul",
            variant="primary",
            scale=1,
        )

    gr.Markdown("## Bulunan kaynaklar")

    with gr.Tabs():
        with gr.Tab("Kanunlar"):
            laws_output = gr.HTML()

        with gr.Tab("Mahkeme kararları"):
            courts_output = gr.HTML()

    with gr.Accordion("Almanca arama sorgusunu göster", open=False):
        query_de = gr.Textbox(
            label="Aramada kullanılan sorgu",
            interactive=False,
        )

    search_button.click(
        fn=run_search,
        inputs=[question, top_k],
        outputs=[laws_output, courts_output, query_de],
        concurrency_limit=1,
    )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
        css=CSS,
    )