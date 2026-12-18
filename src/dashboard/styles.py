"""Custom pure-neutral dark styling & streaming UI components for AdaptPrice.

Inspired directly by E:\\TBOTicketMVP's OpsDesk design tokens:
  - Pure neutral carbon dark palette (zero blue tint):
      bgPrimary:   #0D0D0D
      bgSurface:   #171717
      bgElevated:  #212121
      border:      #2A2A2A / #3D3D3D
      textPrimary: #ECECEC | textSecondary: #9B9B9B | textMuted: #6E6E6E
  - Muted semantic status accents:
      success: #7DB38A (bg #141F17, border #223627)
      warn:    #D4A65A (bg #211C13, border #392F1E)
      danger:  #E07A7A (bg #221515, border #3B2323)
  - Crisp 8px card radii, 6px button radii, tabular numerals, pulsing live dot,
    and word-by-word streaming animation with blinking cursor.
"""

from __future__ import annotations

import html
import json
import streamlit as st
import streamlit.components.v1 as components

# Exact TBOTicketMVP pure-neutral dark tokens shared across CSS and Plotly charts
COLORS = {
    "bg": "#0D0D0D",
    "surface": "#171717",
    "surface_alt": "#212121",
    "hover": "#1F1F1F",
    "hover_strong": "#262626",
    "btn_secondary": "#2F2F2F",
    "btn_primary": "#FFFFFF",
    "btn_primary_text": "#0D0D0D",
    "border": "#2A2A2A",
    "border_strong": "#3D3D3D",
    "border_subtle": "#222222",
    "text_primary": "#ECECEC",
    "text_secondary": "#9B9B9B",
    "text_muted": "#6E6E6E",
    "accent_green": "#7DB38A",
    "accent_green_soft": "#141F17",
    "accent_green_border": "#223627",
    "warn_amber": "#D4A65A",
    "warn_bg": "#211C13",
    "warn_border": "#392F1E",
    "danger_red": "#E07A7A",
    "danger_soft": "#221515",
    "danger_border": "#3B2323",
    "neutral_line": "#9B9B9B",
}


def inject_global_styles() -> None:
    """Inject TBOTicketMVP-inspired pure neutral dark CSS into Streamlit."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --bg-primary: {COLORS['bg']};
            --bg-surface: {COLORS['surface']};
            --bg-elevated: {COLORS['surface_alt']};
            --border-subtle: {COLORS['border']};
            --border-strong: {COLORS['border_strong']};
            --text-primary: {COLORS['text_primary']};
            --text-secondary: {COLORS['text_secondary']};
            --text-muted: {COLORS['text_muted']};
            --status-success-text: {COLORS['accent_green']};
            --status-success-bg: {COLORS['accent_green_soft']};
            --status-success-border: {COLORS['accent_green_border']};
            --status-warn-text: {COLORS['warn_amber']};
            --status-warn-bg: {COLORS['warn_bg']};
            --status-warn-border: {COLORS['warn_border']};
            --status-danger-text: {COLORS['danger_red']};
            --status-danger-bg: {COLORS['danger_soft']};
            --status-danger-border: {COLORS['danger_border']};
            --radius-card: 8px;
            --radius-btn: 6px;
            --ease-standard: cubic-bezier(0.4, 0, 0.2, 1);
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            color: var(--text-primary);
        }}

        .stApp {{
            background-color: var(--bg-primary);
        }}

        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header[data-testid="stHeader"] {{
            background: rgba(13, 13, 13, 0.88);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #1E1E1E;
        }}

        /* Dense, crisp full-width multi-pane workspace */
        .block-container {{
            padding-top: 1.15rem;
            padding-bottom: 2.2rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 1580px;
        }}

        /* Pure neutral sidebar */
        section[data-testid="stSidebar"] {{
            background-color: #111111;
            border-right: 1px solid var(--border-subtle);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.1rem;
        }}

        /* Pure neutral scrollbars matching TBOTicketMVP */
        ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
        ::-webkit-scrollbar-track {{ background: var(--bg-primary); }}
        ::-webkit-scrollbar-thumb {{ background: var(--border-subtle); border-radius: 3px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: var(--border-strong); }}

        /* Brand mark */
        .ap-brand {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0.2rem 0 0.95rem 0;
            border-bottom: 1px solid var(--border-subtle);
            margin-bottom: 0.9rem;
        }}
        .ap-brand-dot {{
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--status-success-text);
            animation: agentPulse 1.6s var(--ease-standard) infinite;
        }}
        .ap-brand-name {{
            font-size: 1.06rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-primary);
        }}
        .ap-brand-tag {{
            font-size: 0.7rem;
            color: var(--text-muted);
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        /* Compact top header */
        .ap-header {{
            margin-bottom: 0.7rem;
            animation: apFadeIn 0.25s var(--ease-standard);
        }}
        .ap-title {{
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--text-primary);
            margin: 0 0 0.3rem 0;
            line-height: 1.2;
        }}
        .ap-subtitle-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-size: 0.76rem;
            font-weight: 500;
            color: var(--text-secondary);
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            padding: 3px 10px;
            border-radius: 999px;
        }}
        .ap-subtitle-dot {{
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background: var(--status-success-text);
            animation: agentPulse 1.5s var(--ease-standard) infinite;
        }}

        /* Workspace Pane Containers (TBOTicketMVP 8px neutral dark cards) */
        .ap-card {{
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            padding: 0.9rem 1rem;
            transition: border-color 150ms var(--ease-standard), background-color 150ms var(--ease-standard);
            animation: apFadeIn 0.25s var(--ease-standard);
        }}
        .ap-card:hover {{
            border-color: var(--border-strong);
        }}
        .ap-card-accent {{
            background: var(--status-success-bg);
            border: 1px solid var(--status-success-border);
        }}
        .ap-pane-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.55rem;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid var(--border-subtle);
        }}
        .ap-pane-title {{
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-secondary);
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }}
        .ap-live-dot {{
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background: var(--status-success-text);
            display: inline-block;
            animation: agentPulse 1.2s var(--ease-standard) infinite;
        }}

        /* Section headers */
        .ap-section-label {{
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}
        .ap-section-title {{
            font-size: 0.98rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
        }}
        .ap-muted {{
            color: var(--text-secondary);
            font-size: 0.83rem;
            line-height: 1.48;
        }}

        /* KPI typography */
        .ap-kpi-label {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: var(--text-secondary);
            margin-bottom: 0.28rem;
        }}
        .ap-kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            color: var(--text-primary);
        }}
        .ap-kpi-green {{ color: var(--status-success-text); }}
        .ap-kpi-red {{ color: var(--status-danger-text); }}
        .ap-kpi-amber {{ color: var(--status-warn-text); }}
        .ap-kpi-sub {{
            font-size: 0.76rem;
            color: var(--text-secondary);
            margin-top: 0.25rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Muted Semantic Status Badges (exact TBOTicketMVP style) */
        .ap-badge {{
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }}
        .ap-badge-green {{
            background: var(--status-success-bg);
            color: var(--status-success-text);
            border: 1px solid var(--status-success-border);
        }}
        .ap-badge-amber {{
            background: var(--status-warn-bg);
            color: var(--status-warn-text);
            border: 1px solid var(--status-warn-border);
        }}
        .ap-badge-red {{
            background: var(--status-danger-bg);
            color: var(--status-danger-text);
            border: 1px solid var(--status-danger-border);
        }}
        .ap-badge-muted {{
            background: var(--bg-elevated);
            color: var(--text-secondary);
            border: 1px solid var(--border-subtle);
        }}

        /* Inventory meter */
        .ap-meter-track {{
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: #262626;
            overflow: hidden;
            margin: 0.45rem 0 0.4rem 0;
        }}
        .ap-meter-fill {{
            height: 100%;
            border-radius: 999px;
            transition: width 0.4s var(--ease-standard);
        }}

        /* Compact key-value rows */
        .ap-compare-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.38rem 0;
            border-bottom: 1px solid #222222;
            font-size: 0.83rem;
            font-variant-numeric: tabular-nums;
        }}
        .ap-compare-row:last-child {{ border-bottom: none; }}
        .ap-compare-key {{ color: var(--text-secondary); }}
        .ap-compare-val {{ font-weight: 600; color: var(--text-primary); }}

        /* Pipeline diagram (About page) */
        .ap-pipeline {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            padding: 1rem;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            margin: 0.65rem 0 1.15rem 0;
        }}
        .ap-pipe-step {{
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-btn);
            padding: 0.5rem 0.85rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--text-primary);
        }}
        .ap-pipe-step-final {{
            background: var(--status-success-bg);
            border: 1px solid var(--status-success-border);
            color: var(--status-success-text);
        }}
        .ap-pipe-arrow {{
            color: var(--text-muted);
            font-weight: 600;
        }}

        /* Disclaimer bar */
        .ap-disclaimer {{
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--border-strong);
            border-radius: var(--radius-btn);
            padding: 0.65rem 0.9rem;
            font-size: 0.77rem;
            color: var(--text-secondary);
            line-height: 1.46;
            margin-top: 0.65rem;
        }}

        /* TBOTicketMVP crisp monochrome primary & neutral secondary buttons */
        div.stButton > button {{
            background-color: var(--bg-elevated);
            color: var(--text-primary);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-btn);
            font-size: 0.8rem;
            font-weight: 500;
            padding: 0.4rem 0.65rem;
            transition: all 150ms var(--ease-standard);
        }}
        div.stButton > button:hover {{
            background-color: #262626;
            border-color: var(--border-strong);
            color: #FFFFFF;
        }}
        div.stButton > button:active {{
            transform: scale(0.98);
        }}
        div.stButton > button[kind="primary"] {{
            background-color: #FFFFFF;
            border: 1px solid #FFFFFF;
            color: #0D0D0D;
            font-weight: 600;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: #E5E5E5;
            border-color: #E5E5E5;
            color: #0D0D0D;
        }}

        /* Keyframes from TBOTicketMVP */
        @keyframes agentPulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.35; transform: scale(0.9); }}
        }}
        @keyframes cursorBlink {{
            0%, 100% {{ opacity: 1; }}
            50% {{ opacity: 0.12; }}
        }}
        @keyframes apFadeIn {{
            from {{ opacity: 0; transform: translateY(4px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row_animated(
    cards: list[dict[str, object]],
    animation_key: str,
) -> None:
    """Render 4 sleek TBOTicketMVP-styled KPI cards with count-up animation."""
    cards_html = []
    for idx, c in enumerate(cards):
        tone = c.get("tone", "default")
        val_cls = "ap-kpi-value"
        if tone == "green":
            val_cls += " ap-kpi-green"
        elif tone == "red":
            val_cls += " ap-kpi-red"
        elif tone == "amber":
            val_cls += " ap-kpi-amber"

        card_cls = "kpi-card kpi-card-accent" if c.get("highlight") else "kpi-card"
        num_val = c.get("numeric_value")
        num_attr = f'data-target="{float(num_val):.4f}"' if num_val is not None else ""
        prefix = html.escape(str(c.get("prefix", "")))
        suffix = html.escape(str(c.get("suffix", "")))
        decimals = int(c.get("decimals", 2))
        label = html.escape(str(c["label"]))
        value_text = html.escape(str(c["value_text"]))
        subtitle = html.escape(str(c.get("subtitle", "")))

        cards_html.append(
            f"""
            <div class="{card_cls}" style="animation-delay:{idx * 45}ms;">
              <div class="kpi-label">{label}</div>
              <div class="{val_cls}" id="kpi-{idx}" {num_attr}
                   data-prefix="{prefix}" data-suffix="{suffix}" data-decimals="{decimals}">
                {value_text}
              </div>
              <div class="kpi-sub">{subtitle}</div>
            </div>
            """
        )

    safe_key = html.escape(animation_key)
    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: 'Inter', system-ui, -apple-system, sans-serif;
          color: {COLORS['text_primary']};
          overflow: hidden;
        }}
        .kpi-grid {{
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 10px;
          padding: 2px 0;
        }}
        .kpi-card {{
          background: {COLORS['surface']};
          border: 1px solid {COLORS['border']};
          border-radius: 8px;
          padding: 13px 15px;
          min-width: 0;
          opacity: 0;
          animation: fadeUp 0.26s cubic-bezier(0.4, 0, 0.2, 1) forwards;
        }}
        .kpi-card-accent {{
          background: {COLORS['accent_green_soft']};
          border: 1px solid {COLORS['accent_green_border']};
        }}
        .kpi-label {{
          font-size: 10.5px;
          font-weight: 600;
          letter-spacing: 0.06em;
          text-transform: uppercase;
          color: {COLORS['text_secondary']};
          margin-bottom: 5px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .ap-kpi-value {{
          font-size: clamp(18px, 2.1vw, 25px);
          font-weight: 700;
          letter-spacing: -0.025em;
          font-variant-numeric: tabular-nums;
          line-height: 1.15;
          color: {COLORS['text_primary']};
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .ap-kpi-green {{ color: {COLORS['accent_green']}; }}
        .ap-kpi-red {{ color: {COLORS['danger_red']}; }}
        .ap-kpi-amber {{ color: {COLORS['warn_amber']}; }}
        .kpi-sub {{
          font-size: 11.5px;
          color: {COLORS['text_secondary']};
          margin-top: 5px;
          font-variant-numeric: tabular-nums;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        @keyframes fadeUp {{
          from {{ opacity: 0; transform: translateY(5px); }}
          to {{ opacity: 1; transform: translateY(0); }}
        }}
      </style>
    </head>
    <body>
      <div class="kpi-grid" data-anim-key="{safe_key}">
        {"".join(cards_html)}
      </div>
      <script>
        (function() {{
          const duration = 360;
          const els = document.querySelectorAll('[data-target]');
          const start = performance.now();
          function fmt(val, dec) {{
            return val.toLocaleString('en-GB', {{
              minimumFractionDigits: dec,
              maximumFractionDigits: dec
            }});
          }}
          function tick(now) {{
            const t = Math.min(1, (now - start) / duration);
            const ease = 1 - Math.pow(1 - t, 3);
            els.forEach(el => {{
              const target = parseFloat(el.dataset.target);
              const prefix = el.dataset.prefix || '';
              const suffix = el.dataset.suffix || '';
              const dec = parseInt(el.dataset.decimals || '2', 10);
              const cur = target * ease;
              el.textContent = prefix + fmt(cur, dec) + suffix;
            }});
            if (t < 1) requestAnimationFrame(tick);
          }}
          requestAnimationFrame(tick);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(component_html, height=106, scrolling=False)


def render_streaming_pricing_brief(
    title: str,
    stages: list[str],
    narrative: str,
    bullets: list[str],
    stream_key: str,
    height: int = 205,
) -> None:
    """Render TBOTicketMVP-inspired multi-stage thinking + word-by-word streaming card.

    All displayed text comes strictly from real engine outputs (no invented AI text).
    Runs entirely client-side so Streamlit reruns stay instant and responsive.
    """
    stages_json = json.dumps(stages)
    narrative_json = json.dumps(narrative)
    bullets_json = json.dumps(bullets)
    safe_title = html.escape(title)
    safe_key = html.escape(stream_key)

    comp_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: 'Inter', system-ui, -apple-system, sans-serif;
          color: {COLORS['text_primary']};
          overflow: hidden;
        }}
        .stream-box {{
          background: {COLORS['surface']};
          border: 1px solid {COLORS['border']};
          border-radius: 8px;
          padding: 13px 15px;
          height: {height - 4}px;
          display: flex;
          flex-direction: column;
          justify-content: flex-start;
        }}
        .stream-hdr {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 8px;
          margin-bottom: 9px;
          border-bottom: 1px solid {COLORS['border']};
        }}
        .stream-title {{
          display: inline-flex;
          align-items: center;
          gap: 8px;
          font-size: 11px;
          font-weight: 600;
          letter-spacing: 0.06em;
          text-transform: uppercase;
          color: {COLORS['text_secondary']};
        }}
        .pulse-dot {{
          width: 7px;
          height: 7px;
          border-radius: 999px;
          background: {COLORS['accent_green']};
          animation: pulse 1.1s cubic-bezier(0.4, 0, 0.2, 1) infinite;
        }}
        .pulse-dot.done {{
          animation: none;
          opacity: 0.9;
        }}
        .stage-pill {{
          font-size: 11px;
          font-weight: 500;
          padding: 2px 8px;
          border-radius: 999px;
          background: {COLORS['surface_alt']};
          border: 1px solid {COLORS['border']};
          color: {COLORS['text_secondary']};
        }}
        .stage-pill.done {{
          background: {COLORS['accent_green_soft']};
          border-color: {COLORS['accent_green_border']};
          color: {COLORS['accent_green']};
        }}
        .stream-body {{
          font-size: 13px;
          line-height: 1.52;
          color: {COLORS['text_primary']};
          min-height: 44px;
        }}
        .cursor {{
          display: inline-block;
          width: 2px;
          height: 13px;
          background: {COLORS['accent_green']};
          margin-left: 3px;
          vertical-align: -2px;
          animation: blink 0.85s cubic-bezier(0.4, 0, 0.2, 1) infinite;
        }}
        .bullet-list {{
          margin-top: 9px;
          display: flex;
          flex-direction: column;
          gap: 5px;
        }}
        .bullet-item {{
          font-size: 12px;
          color: {COLORS['text_secondary']};
          background: {COLORS['surface_alt']};
          border: 1px solid {COLORS['border']};
          border-radius: 6px;
          padding: 5px 9px;
          opacity: 0;
          transform: translateY(4px);
          transition: opacity 0.28s ease, transform 0.28s ease;
        }}
        .bullet-item.visible {{
          opacity: 1;
          transform: translateY(0);
        }}
        @keyframes pulse {{
          0%, 100% {{ opacity: 1; transform: scale(1); }}
          50% {{ opacity: 0.3; transform: scale(0.88); }}
        }}
        @keyframes blink {{
          0%, 100% {{ opacity: 1; }}
          50% {{ opacity: 0.12; }}
        }}
      </style>
    </head>
    <body>
      <div class="stream-box" data-stream-key="{safe_key}">
        <div class="stream-hdr">
          <span class="stream-title"><span id="dot" class="pulse-dot"></span>{safe_title}</span>
          <span id="stage" class="stage-pill">Initialising...</span>
        </div>
        <div class="stream-body"><span id="text"></span><span id="cursor" class="cursor"></span></div>
        <div id="bullets" class="bullet-list"></div>
      </div>
      <script>
        (function() {{
          const stages = {stages_json};
          const narrative = {narrative_json};
          const bullets = {bullets_json};

          const dotEl = document.getElementById('dot');
          const stageEl = document.getElementById('stage');
          const textEl = document.getElementById('text');
          const cursorEl = document.getElementById('cursor');
          const bulletsEl = document.getElementById('bullets');

          bullets.forEach(b => {{
            const div = document.createElement('div');
            div.className = 'bullet-item';
            div.textContent = b;
            bulletsEl.appendChild(div);
          }});

          let sIdx = 0;
          function runStages() {{
            if (sIdx < stages.length) {{
              stageEl.textContent = stages[sIdx];
              sIdx += 1;
              setTimeout(runStages, 260);
            }} else {{
              stageEl.textContent = 'Streaming synthesis...';
              streamWords();
            }}
          }}

          const words = narrative.split(' ');
          let wIdx = 0;
          function streamWords() {{
            if (wIdx < words.length) {{
              textEl.textContent = words.slice(0, wIdx + 1).join(' ');
              wIdx += 1;
              const delay = 22 + Math.floor(Math.random() * 24);
              setTimeout(streamWords, delay);
            }} else {{
              cursorEl.style.display = 'none';
              dotEl.classList.add('done');
              stageEl.textContent = 'Ready';
              stageEl.classList.add('done');
              revealBullets(0);
            }}
          }}

          function revealBullets(i) {{
            const items = bulletsEl.querySelectorAll('.bullet-item');
            if (i < items.length) {{
              items[i].classList.add('visible');
              setTimeout(() => revealBullets(i + 1), 150);
            }}
          }}

          runStages();
        }})();
      </script>
    </body>
    </html>
    """
    components.html(comp_html, height=height, scrolling=False)


def render_inventory_meter(
    available_inventory: float,
    expected_units_sold: float,
    predicted_demand: float,
) -> None:
    """Render clean TBOTicketMVP-styled inventory status meter."""
    inv = max(0.0, float(available_inventory))
    sold = max(0.0, float(expected_units_sold))
    demand = max(0.0, float(predicted_demand))
    stock_left = max(0.0, inv - sold)

    if inv <= 0:
        pct_remaining = 0.0
        status_label = "Out of Stock"
        badge_cls = "ap-badge-red"
        bar_color = COLORS["danger_red"]
    elif demand > inv:
        pct_remaining = 0.0
        status_label = "Sell-Out Cap"
        badge_cls = "ap-badge-red"
        bar_color = COLORS["danger_red"]
    else:
        pct_remaining = min(100.0, (stock_left / inv) * 100.0)
        if pct_remaining < 25.0 or stock_left < 20:
            status_label = "Low Stock"
            badge_cls = "ap-badge-amber"
            bar_color = COLORS["warn_amber"]
        else:
            status_label = "Healthy"
            badge_cls = "ap-badge-green"
            bar_color = COLORS["accent_green"]

    st.markdown(
        f"""
        <div class="ap-card" style="margin-top: 0.6rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.3rem;">
            <span class="ap-section-label" style="margin:0;">Inventory (Simulated)</span>
            <span class="ap-badge {badge_cls}">{status_label}</span>
          </div>
          <div class="ap-kpi-value" style="font-size:1.3rem;">{inv:,.0f} <span style="font-size:0.8rem; color:{COLORS['text_secondary']}; font-weight:500;">units</span></div>
          <div class="ap-meter-track">
            <div class="ap-meter-fill" style="width:{max(pct_remaining, 4.0 if inv > 0 else 0.0):.1f}%; background:{bar_color};"></div>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:{COLORS['text_secondary']}; font-variant-numeric:tabular-nums;">
            <span>Sold: {sold:,.1f}</span>
            <span>Left: {stock_left:,.0f} ({pct_remaining:.0f}%)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_diagram() -> None:
    """Render clean horizontal AdaptPrice ML pipeline diagram for the About page."""
    st.markdown(
        """
        <div class="ap-pipeline">
          <div class="ap-pipe-step">Data</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step">Feature Engineering</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step">Demand Model</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step">Price Optimiser</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step ap-pipe-step-final">Recommended Price</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
