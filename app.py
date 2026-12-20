"""
Style Finder - AI Fashion Recommendation Application
"""

import html
import inspect
import random

import gradio as gr
import pandas as pd
from pathlib import Path
from PIL import Image

from models.llm_service import analyze_outfit
from models.image_processor import ImageProcessor


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = DATA_DIR / "embeddings.pkl"

# Gradio 6 moved theme/css/head from Blocks() to launch().
GRADIO_MAJOR = int(gr.__version__.split(".")[0])

DEFAULT_TOP_K = 5


def _component(cls, **kwargs):
    """
    Build a Gradio component, dropping keyword arguments the
    installed Gradio version does not support (keeps the app
    working across Gradio 5.x and 6.x).
    """
    params = inspect.signature(cls.__init__).parameters
    accepts_any = any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in params.values()
    )
    if not accepts_any:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return cls(**kwargs)


class StyleFinderApp:

    def __init__(self):
        # Load image processor
        self.image_processor = ImageProcessor()

        # Load fashion dataset
        if not DATASET_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found: {DATASET_PATH}\n"
                "Run scripts/download_dataset.py and "
                "scripts/build_embeddings.py first."
            )

        self.data = pd.read_pickle(DATASET_PATH)

        print(
            f"Loaded {len(self.data)} fashion products."
        )

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------

    def find_matches(self, image, category, threshold, top_k=DEFAULT_TOP_K):
        """
        Encode an image and return (products, message).
        `message` is None on success, otherwise a user-facing reason.
        """

        if image is None:
            return [], "Please upload an image."

        # Generate CLIP embedding
        result = self.image_processor.encode_image(image)
        user_vector = result["vector"]

        if user_vector is None:
            return [], "Unable to process the image."

        # Find similar products with filters
        similar_products = (
            self.image_processor.find_similar_products(
                user_vector=user_vector,
                dataset=self.data,
                top_k=int(top_k),
                category=category,
                min_similarity=threshold
            )
        )

        if not similar_products:
            return [], (
                "No products met the selected similarity "
                "threshold. Try a lower threshold or "
                "choose another category."
            )

        return similar_products, None

    @staticmethod
    def build_gallery(products):
        """
        Convert products into (image_path, caption) gallery items.
        """

        gallery = []

        for product in products:
            image_path = product["image_path"]

            if Path(image_path).exists():
                caption = (
                    f"{product['name']} | "
                    f"{product['color']} | "
                    f"Similarity: {product['similarity']:.3f}"
                )

                gallery.append((image_path, caption))

        return gallery

    def process_image(self, image, category, threshold):
        """
        Analyze an image and recommend similar products.

        Returns (analysis_markdown, gallery). Kept for scripts and
        callers that expect the original, non-streaming behaviour.
        """

        products, message = self.find_matches(
            image, category, threshold
        )

        if message:
            return message, []

        # OpenAI explains the retrieved products
        analysis = analyze_outfit(
            image=image,
            products=products
        )

        return analysis, self.build_gallery(products)

    def search(self, image, category, threshold, top_k):
        """
        Streaming handler for the UI: shows product matches as soon
        as CLIP finishes, then fills in the AI stylist analysis.

        Yields (status_html, gallery, matches_html, analysis_markdown).
        """

        if image is None:
            yield (
                status_html("Add a photo first", "Upload, paste or snap an outfit, then press <b>Find similar styles</b>.", "warn"),
                gr.update(value=[], visible=False),
                EMPTY_MATCHES_HTML,
                EMPTY_ANALYSIS_MD,
            )
            return

        yield (
            status_html("Searching the catalog…", "Comparing your image against product embeddings.", "busy"),
            gr.update(value=[], visible=False),
            LOADING_MATCHES_HTML,
            EMPTY_ANALYSIS_MD,
        )

        try:
            products, message = self.find_matches(
                image, category, threshold, top_k
            )
        except Exception as error:  # surface unexpected failures in the UI
            yield (
                status_html("Search failed", html.escape(str(error)), "error"),
                gr.update(value=[], visible=False),
                EMPTY_MATCHES_HTML,
                EMPTY_ANALYSIS_MD,
            )
            return

        if message:
            yield (
                status_html("No matches yet", html.escape(message), "warn"),
                gr.update(value=[], visible=False),
                EMPTY_MATCHES_HTML,
                EMPTY_ANALYSIS_MD,
            )
            return

        gallery = self.build_gallery(products)
        matches = matches_html(products)
        scope = "all categories" if category in (None, "", "All") else html.escape(str(category))
        found = (
            f"{len(products)} similar product{'s' if len(products) != 1 else ''} "
            f"in {scope}"
        )

        yield (
            status_html(found, "Your AI stylist is reviewing the look…", "busy"),
            gr.update(value=gallery, visible=bool(gallery)),
            matches,
            "_Writing styling notes…_",
        )

        analysis = analyze_outfit(
            image=image,
            products=products
        ) or ""

        if analysis.startswith("Error") or analysis.startswith("AI analysis is unavailable"):
            yield (
                status_html(found, "Matches are ready. AI styling notes are unavailable right now.", "ok"),
                gr.update(value=gallery, visible=bool(gallery)),
                matches,
                f"> **AI analysis unavailable**\n>\n> {analysis}",
            )
            return

        yield (
            status_html(found, "Matches and styling notes are ready.", "ok"),
            gr.update(value=gallery, visible=bool(gallery)),
            matches,
            analysis,
        )


# ----------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------

def status_html(title, detail="", tone="idle"):
    return (
        f'<div class="sf-status sf-status--{tone}" role="status">'
        f'<span class="sf-status__dot" aria-hidden="true"></span>'
        f'<div><strong>{title}</strong>'
        f'{f"<span>{detail}</span>" if detail else ""}</div></div>'
    )


def matches_html(products):
    rows = []
    for rank, product in enumerate(products, start=1):
        score = float(product.get("similarity", 0.0))
        width = max(4, min(100, round(score * 100)))
        meta = " · ".join(
            html.escape(str(value))
            for value in (product.get("category"), product.get("color"))
            if value and str(value).lower() != "nan"
        )
        rows.append(
            '<li class="sf-match">'
            f'<span class="sf-match__rank">{rank:02d}</span>'
            '<div class="sf-match__body">'
            f'<strong>{html.escape(str(product.get("name", "Unknown product")))}</strong>'
            f'<span class="sf-match__meta">{meta}</span>'
            '</div>'
            '<div class="sf-match__score">'
            f'<span>{score:.3f}</span>'
            f'<span class="sf-bar"><span style="width:{width}%"></span></span>'
            '</div>'
            '</li>'
        )
    return (
        '<div class="sf-matches">'
        '<div class="sf-matches__head"><span>Product</span><span>Similarity</span></div>'
        f'<ol>{"".join(rows)}</ol>'
        '<p class="sf-footnote">Similarity is CLIP cosine similarity: visual resemblance, not an exact-product guarantee.</p>'
        '</div>'
    )


EMPTY_MATCHES_HTML = (
    '<div class="sf-empty">'
    '<div class="sf-empty__art" aria-hidden="true"><span></span><span></span><span></span></div>'
    '<strong>Your matches will appear here</strong>'
    '<p>Upload a clothing photo and we\'ll surface visually similar pieces from the catalog.</p>'
    '</div>'
)

LOADING_MATCHES_HTML = (
    '<div class="sf-skeleton" aria-hidden="true">'
    + "".join('<div class="sf-skeleton__row"><span></span><span></span><span></span></div>' for _ in range(4))
    + '</div>'
)

EMPTY_ANALYSIS_MD = (
    "Once matches are found, your AI stylist will describe the pieces, "
    "colors and overall style, and suggest ways to wear them."
)


def hero_html(product_count, category_count):
    return f"""
<header class="sf-hero">
  <div class="sf-hero__brand">
    <span class="sf-logo" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="M9 3 4 6l2 5 2-1v11h8V10l2 1 2-5-5-3c0 1.7-1.3 3-3 3S9 4.7 9 3Z"/></svg>
    </span>
    <span class="sf-wordmark">Style&nbsp;Finder</span>
    <span class="sf-pill">AI&nbsp;stylist</span>
  </div>
  <h1>Find the look.<br><em>Then find it in the catalog.</em></h1>
  <p class="sf-hero__lead">Upload any outfit photo. CLIP matches it against
  {product_count:,} products, and an AI stylist explains the style and how to wear it.</p>
  <ol class="sf-steps">
    <li><span>1</span>Upload a photo</li>
    <li><span>2</span>Refine filters</li>
    <li><span>3</span>Browse matches &amp; notes</li>
  </ol>
  <dl class="sf-stats">
    <div><dt>Products</dt><dd>{product_count:,}</dd></div>
    <div><dt>Categories</dt><dd>{category_count}</dd></div>
    <div><dt>Model</dt><dd>CLIP ViT-B/32</dd></div>
  </dl>
</header>
"""


def sample_images(data, count=5):
    """
    Pick a few catalog images that exist on disk to use as examples.
    """
    if "image_path" not in data:
        return []
    paths = [
        str(p) for p in data["image_path"].dropna().astype(str).tolist()
        if Path(p).exists()
    ]
    if not paths:
        return []
    random.Random(7).shuffle(paths)
    return paths[:count]


# ----------------------------------------------------------------------
# Theme & styles
# ----------------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#fbf3ee", c100="#f6e2d6", c200="#edc3ac", c300="#e19e7c",
        c400="#d27a52", c500="#b9592f", c600="#9f4825", c700="#813a1f",
        c800="#66301c", c900="#522819", c950="#2c130b",
    ),
    neutral_hue=gr.themes.Color(
        c50="#faf8f5", c100="#f3efe9", c200="#e6e0d7", c300="#d3cabe",
        c400="#a89e91", c500="#7d7469", c600="#5f574e", c700="#48413a",
        c800="#2e2925", c900="#1f1b18", c950="#141110",
    ),
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f7f4ef",
    body_background_fill_dark="#121010",
    body_text_color="#1f1b18",
    body_text_color_dark="#efe9e1",
    block_background_fill="#ffffff",
    block_background_fill_dark="#1b1816",
    block_border_color="#e6e0d7",
    block_border_color_dark="#2e2925",
    block_border_width="1px",
    block_shadow="0 1px 2px rgba(31,27,24,.04), 0 8px 24px rgba(31,27,24,.05)",
    block_shadow_dark="none",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_width="0px",
    block_label_text_color="#7d7469",
    block_label_text_color_dark="#a89e91",
    block_title_text_weight="600",
    input_background_fill="#faf8f5",
    input_background_fill_dark="#211d1a",
    input_border_color="#e6e0d7",
    input_border_color_dark="#3a342f",
    input_border_color_focus="#d27a52",
    input_border_color_focus_dark="#d27a52",
    button_primary_background_fill="#1f1b18",
    button_primary_background_fill_hover="#9f4825",
    button_primary_background_fill_dark="#efe9e1",
    button_primary_background_fill_hover_dark="#e19e7c",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#1f1b18",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f3efe9",
    button_secondary_background_fill_dark="#1b1816",
    button_secondary_background_fill_hover_dark="#2e2925",
    button_secondary_border_color="#d3cabe",
    button_secondary_border_color_dark="#3a342f",
    button_large_radius="12px",
    slider_color="#b9592f",
    slider_color_dark="#e19e7c",
    color_accent_soft="#f6e2d6",
    color_accent_soft_dark="#3a2218",
)

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,400;1,9..144,500&display=swap" rel="stylesheet">
"""

CSS = """
:root {
  --sf-ink: #1f1b18; --sf-muted: #7d7469; --sf-line: #e6e0d7; --sf-soft: #faf8f5;
  --sf-accent: #b9592f; --sf-accent-soft: #f6e2d6; --sf-ok: #2f7d5b; --sf-warn: #a86a12; --sf-err: #b3362f;
  --sf-serif: "Fraunces", "Iowan Old Style", Georgia, serif;
}
.dark {
  --sf-ink: #efe9e1; --sf-muted: #a89e91; --sf-line: #2e2925; --sf-soft: #211d1a;
  --sf-accent: #e19e7c; --sf-accent-soft: #3a2218; --sf-ok: #6cc59b; --sf-warn: #e3b35c; --sf-err: #f08a80;
}
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; padding: 0 20px 48px !important; }
footer { opacity: .6; }

/* Hero ---------------------------------------------------------------- */
.sf-hero { position: relative; padding: 36px 4px 28px; display: grid; gap: 14px; }
.sf-hero__brand { display: flex; align-items: center; gap: 10px; }
.sf-logo { display: grid; place-items: center; width: 34px; height: 34px; border-radius: 10px; background: var(--sf-ink); color: #f7f4ef; }
.dark .sf-logo { color: #1f1b18; }
.sf-logo svg { width: 19px !important; height: 19px !important; display: block; }
.sf-logo svg path { stroke: #f7f4ef !important; }
.dark .sf-logo svg path { stroke: #1f1b18 !important; }
.sf-wordmark { font-family: var(--sf-serif); font-size: 21px; font-weight: 600; letter-spacing: -.02em; color: var(--sf-ink); }
.sf-pill { font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--sf-accent); background: var(--sf-accent-soft); padding: 4px 9px; border-radius: 99px; }
.sf-hero h1 { font-family: var(--sf-serif); font-weight: 500; font-size: clamp(32px, 5vw, 54px); line-height: 1.04; letter-spacing: -.03em; margin: 10px 0 0; color: var(--sf-ink); }
.sf-hero h1 em { font-style: italic; font-weight: 400; color: var(--sf-accent); }
.sf-hero__lead { max-width: 60ch; margin: 0; font-size: 16px; line-height: 1.6; color: var(--sf-muted); }
.sf-steps { list-style: none; display: flex; flex-wrap: wrap; gap: 8px; padding: 0; margin: 6px 0 0; }
.sf-steps li { white-space: nowrap; line-height: 1.2; display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px 6px 6px; border: 1px solid var(--sf-line); border-radius: 99px; font-size: 13px; color: var(--sf-ink); background: var(--block-background-fill); }
.sf-steps li span { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%; background: var(--sf-accent-soft); color: var(--sf-accent); font-size: 12px; font-weight: 700; }
.sf-stats { position: absolute; right: 4px; bottom: 30px; display: flex; gap: 28px; margin: 0; }
.sf-stats div { text-align: right; }
.sf-stats dt { font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: var(--sf-muted); }
.sf-stats dd { margin: 2px 0 0; font-family: var(--sf-serif); font-size: 22px; color: var(--sf-ink); }
@media (max-width: 900px) { .sf-stats { position: static; justify-content: flex-start; } .sf-stats div { text-align: left; } }

/* Section labels ------------------------------------------------------ */
.sf-label { display: flex; align-items: baseline; gap: 10px; margin: 2px 2px 2px; }
.sf-label b { font-family: var(--sf-serif); font-weight: 500; font-size: 20px; letter-spacing: -.01em; color: var(--sf-ink); }
.sf-label span { font-size: 11px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--sf-accent); }

/* Panels -------------------------------------------------------------- */
.sf-panel { background: var(--block-background-fill) !important; border: 1px solid var(--sf-line) !important; border-radius: 18px !important; padding: 18px !important; box-shadow: 0 1px 2px rgba(31,27,24,.04), 0 12px 32px rgba(31,27,24,.06); gap: 14px !important; }
.dark .sf-panel { box-shadow: none; }
.sf-panel > .block, .sf-panel .form { box-shadow: none !important; }
@media (min-width: 1000px) { .sf-sticky { position: sticky; top: 16px; align-self: flex-start; } }
.sf-upload { border-style: dashed !important; border-width: 1.5px !important; background: var(--sf-soft) !important; }
.sf-cta { font-size: 16px !important; font-weight: 600 !important; letter-spacing: .01em; min-height: 52px; transition: transform .08s ease, background-color .2s ease !important; }
.sf-cta:active { transform: translateY(1px); }
.sf-tip { font-size: 13px; color: var(--sf-muted); line-height: 1.55; padding: 2px 4px; }
.sf-tip p { margin: 0; }

/* Status -------------------------------------------------------------- */
.sf-status { display: flex; align-items: center; gap: 12px; padding: 14px 16px; border-radius: 14px; border: 1px solid var(--sf-line); background: var(--block-background-fill); }
.sf-status strong { display: block; font-size: 15px; color: var(--sf-ink); }
.sf-status span:not(.sf-status__dot) { display: block; font-size: 13px; color: var(--sf-muted); margin-top: 2px; }
.sf-status__dot { width: 10px; height: 10px; border-radius: 50%; background: var(--sf-muted); flex: none; }
.sf-status--busy .sf-status__dot { background: var(--sf-accent); box-shadow: 0 0 0 0 var(--sf-accent); animation: sf-ping 1.4s ease-out infinite; }
.sf-status--ok .sf-status__dot { background: var(--sf-ok); }
.sf-status--warn { border-color: color-mix(in srgb, var(--sf-warn) 35%, var(--sf-line)); }
.sf-status--warn .sf-status__dot { background: var(--sf-warn); }
.sf-status--error { border-color: color-mix(in srgb, var(--sf-err) 40%, var(--sf-line)); }
.sf-status--error .sf-status__dot { background: var(--sf-err); }
@keyframes sf-ping { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, var(--sf-accent) 55%, transparent); } 100% { box-shadow: 0 0 0 10px transparent; } }

/* Empty / loading ----------------------------------------------------- */
.sf-empty { display: grid; justify-items: center; text-align: center; gap: 6px; padding: 40px 20px 34px; border: 1.5px dashed var(--sf-line); border-radius: 16px; color: var(--sf-muted); }
.sf-empty strong { color: var(--sf-ink); font-size: 16px; font-family: var(--sf-serif); font-weight: 500; font-size: 20px; }
.sf-empty p { margin: 0; max-width: 42ch; font-size: 14px; line-height: 1.55; }
.sf-empty__art { display: flex; gap: 8px; margin-bottom: 10px; }
.sf-empty__art span { width: 46px; height: 60px; border-radius: 10px; background: linear-gradient(160deg, var(--sf-accent-soft), var(--sf-soft)); border: 1px solid var(--sf-line); }
.sf-empty__art span:nth-child(2) { transform: translateY(-8px); }
.sf-skeleton { display: grid; gap: 10px; }
.sf-skeleton__row { display: grid; grid-template-columns: 28px 1fr 120px; gap: 14px; align-items: center; padding: 12px 14px; border: 1px solid var(--sf-line); border-radius: 12px; }
.sf-skeleton__row span { height: 12px; border-radius: 6px; background: linear-gradient(90deg, var(--sf-soft) 0%, var(--sf-line) 50%, var(--sf-soft) 100%); background-size: 200% 100%; animation: sf-shimmer 1.2s linear infinite; }
@keyframes sf-shimmer { to { background-position: -200% 0; } }

/* Match list ---------------------------------------------------------- */
.sf-matches__head { display: flex; justify-content: space-between; padding: 0 14px 6px 52px; font-size: 11px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--sf-muted); }
.sf-matches ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.sf-match { display: grid; grid-template-columns: 28px minmax(0, 1fr) 130px; gap: 12px; align-items: center; padding: 12px 14px; border: 1px solid var(--sf-line); border-radius: 12px; background: var(--block-background-fill); transition: border-color .15s ease, transform .15s ease; }
.sf-match:hover { border-color: var(--sf-accent); transform: translateY(-1px); }
.sf-match__rank { font-family: var(--sf-serif); font-size: 15px; color: var(--sf-accent); }
.sf-match__body strong { display: block; font-size: 14.5px; font-weight: 600; color: var(--sf-ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sf-match__meta { display: block; font-size: 12.5px; color: var(--sf-muted); margin-top: 2px; }
.sf-match__score { display: grid; gap: 5px; justify-items: end; font-variant-numeric: tabular-nums; font-size: 13px; font-weight: 600; color: var(--sf-ink); }
.sf-bar { width: 100%; height: 6px; border-radius: 99px; background: var(--sf-soft); border: 1px solid var(--sf-line); overflow: hidden; }
.sf-bar span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--sf-accent-soft), var(--sf-accent)); }
.sf-footnote { margin: 10px 2px 0; font-size: 12px; color: var(--sf-muted); }
@media (max-width: 560px) { .sf-match { grid-template-columns: 24px minmax(0, 1fr); } .sf-match__score { grid-column: 2; justify-items: start; } .sf-matches__head span:last-child { display: none; } }

/* Gallery ------------------------------------------------------------- */
.sf-gallery { border-radius: 16px !important; }
.sf-gallery .thumbnail-item, .sf-gallery button.thumbnail-item { border-radius: 12px !important; background: #fff !important; }

/* Analysis ------------------------------------------------------------ */
.prose.sf-analysis { border: 0 !important; padding: 0 !important; background: none !important; }
.block.sf-analysis { background: var(--block-background-fill) !important; border: 1px solid var(--sf-line) !important; border-radius: 16px !important; padding: 22px 26px !important; }
.sf-analysis > *:first-child, .sf-analysis .prose > *:first-child, .sf-analysis .md > *:first-child { margin-top: 0 !important; }
.sf-clear { border: 1px solid var(--button-secondary-border-color) !important; }
.sf-analysis .prose, .sf-analysis .md { font-size: 15px; line-height: 1.7; color: var(--sf-ink); max-width: 72ch; }
.sf-analysis h1, .sf-analysis h2, .sf-analysis h3 { font-family: var(--sf-serif); font-weight: 500; letter-spacing: -.01em; }
.sf-analysis h1 { font-size: 26px; } .sf-analysis h2 { font-size: 21px; margin-top: 1.4em; } .sf-analysis h3 { font-size: 17px; }
.sf-analysis blockquote { border-left: 3px solid var(--sf-warn); background: var(--sf-soft); padding: 10px 14px; border-radius: 0 10px 10px 0; margin: 0; }
.sf-analysis li::marker { color: var(--sf-accent); }
.sf-analysis em:only-child { color: var(--sf-muted); }

@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
"""


def build_demo(app):
    """
    Construct the Gradio interface for a loaded StyleFinderApp.
    """

    # Get available categories from the dataset
    categories = sorted(
        app.data["category"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    style_kwargs = {"theme": THEME, "css": CSS, "head": HEAD}
    blocks_kwargs = style_kwargs if GRADIO_MAJOR < 6 else {}

    with gr.Blocks(
        title="AI Style Finder",
        **blocks_kwargs
    ) as demo:

        gr.HTML(hero_html(len(app.data), len(categories)))

        with gr.Row(equal_height=False):

            # ---- Left: input & filters --------------------------------
            with gr.Column(scale=5, min_width=320, elem_classes=["sf-panel", "sf-sticky"]):

                gr.HTML('<div class="sf-label"><span>Step 1</span><b>Your look</b></div>')

                image_input = _component(
                    gr.Image,
                    type="pil",
                    label="Upload Fashion Image",
                    show_label=False,
                    sources=["upload", "clipboard", "webcam"],
                    height=360,
                    placeholder="Drop an outfit photo here, or click to browse",
                    elem_classes=["sf-upload"],
                )

                examples = sample_images(app.data)
                if examples:
                    gr.Examples(
                        examples=[[path] for path in examples],
                        inputs=image_input,
                        label="No photo handy? Try a catalog item",
                        examples_per_page=len(examples),
                    )

                gr.HTML('<div class="sf-label"><span>Step 2</span><b>Refine</b></div>')

                # Category filter
                category_input = gr.Dropdown(
                    choices=["All"] + categories,
                    value="All",
                    label="Product Category",
                    info="Limit matches to one type of product.",
                )

                # Minimum similarity
                similarity_input = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.25,
                    step=0.01,
                    label="Minimum Similarity",
                    info="Higher values return fewer, closer matches.",
                )

                top_k_input = gr.Slider(
                    minimum=1,
                    maximum=12,
                    value=DEFAULT_TOP_K,
                    step=1,
                    label="Number of Results",
                )

                with gr.Row():
                    clear_button = gr.Button(
                        "Clear",
                        variant="secondary",
                        elem_classes=["sf-clear"],
                        scale=1,
                        size="lg",
                    )
                    analyze_button = gr.Button(
                        "Find similar styles",
                        variant="primary",
                        scale=3,
                        size="lg",
                        elem_classes=["sf-cta"],
                    )

                gr.Markdown(
                    "Tip: single garments on a plain background give the "
                    "most accurate matches. Full outfits are compared as a whole.",
                    elem_classes=["sf-tip"],
                )

            # ---- Right: results ---------------------------------------
            with gr.Column(scale=7, min_width=360):

                status_output = gr.HTML(
                    status_html("Ready when you are", "Upload a photo to start your search.")
                )

                gr.HTML('<div class="sf-label"><span>Step 3</span><b>Similar products</b></div>')

                product_gallery = _component(
                    gr.Gallery,
                    label="Similar Fashion Products",
                    show_label=False,
                    columns=3,
                    height="auto",
                    object_fit="contain",
                    preview=False,
                    visible=False,
                    allow_preview=True,
                    elem_classes=["sf-gallery"],
                )

                matches_output = gr.HTML(EMPTY_MATCHES_HTML)

                gr.HTML('<div class="sf-label"><span>AI stylist</span><b>Styling notes</b></div>')

                analysis_output = _component(
                    gr.Markdown,
                    value=EMPTY_ANALYSIS_MD,
                    label="AI Fashion Analysis",
                    elem_classes=["sf-analysis"],
                    container=False,
                )

        outputs = [
            status_output,
            product_gallery,
            matches_output,
            analysis_output,
        ]

        search_event = dict(
            fn=app.search,
            inputs=[
                image_input,
                category_input,
                similarity_input,
                top_k_input,
            ],
            outputs=outputs,
            show_progress="hidden",
        )

        analyze_button.click(**search_event)

        def reset():
            return (
                None,
                "All",
                0.25,
                DEFAULT_TOP_K,
                status_html("Ready when you are", "Upload a photo to start your search."),
                gr.update(value=[], visible=False),
                EMPTY_MATCHES_HTML,
                EMPTY_ANALYSIS_MD,
            )

        clear_button.click(
            fn=reset,
            inputs=None,
            outputs=[
                image_input,
                category_input,
                similarity_input,
                top_k_input,
                *outputs,
            ],
            queue=False,
        )

    demo.sf_launch_kwargs = (
        {} if GRADIO_MAJOR < 6 else style_kwargs
    )

    return demo


# Initialize application
app = StyleFinderApp()
demo = build_demo(app)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=5000,
        share=False,
        allowed_paths=[str(DATA_DIR)],
        **demo.sf_launch_kwargs
    )
