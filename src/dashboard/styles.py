"""Custom pure-neutral dark styling, staged card loaders & streaming UI components.

Inspired directly by E:\\TBOTicketMVP (OpsDesk):
  - Pure neutral carbon dark palette (zero blue tint):
      bgPrimary:   #0D0D0D | bgSurface: #171717 | bgElevated: #212121
      borders:     #2A2A2A / #3D3D3D
      textPrimary: #ECECEC | textSecondary: #9B9B9B | textMuted: #6E6E6E
  - Muted semantic status accents:
      success: #7DB38A (#141F17 / #223627)
      warn:    #D4A65A (#211C13 / #392F1E)
      danger:  #E07A7A (#221515 / #3B2323)
  - Motion & streaming UX:
      * KPI cards show pulsing shimmer skeleton loaders first, then reveal figures
        one by one with smooth count-up transitions.
      * Metric/diagnostic cards run staggered shimmer-loading sweeps before
        revealing values cleanly.
      * Text/narrative cards stream word-by-word with pulsing dot & blinking cursor.
      * Collapsible sidebar shrinks cleanly into a 68px navigable icon rail instead
        of disappearing completely.
"""

from __future__ import annotations

import html
import json
import streamlit as st
import streamlit.components.v1 as components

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


def inject_global_styles(sidebar_collapsed: bool = False) -> None:
    """Inject TBOTicketMVP-inspired pure neutral dark CSS + collapsible icon-rail styling."""
    sb_width = "70px" if sidebar_collapsed else "252px"
    sb_pad = "0.65rem 0.45rem" if sidebar_collapsed else "0.9rem 0.85rem"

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

        /* Replace native full-hide sidebar header & chevron with our persistent icon-rail toggle */
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {{
            display: none !important;
        }}

        /* Collapsible Sidebar / Icon Rail */
        section[data-testid="stSidebar"] {{
            background-color: #111111;
            border-right: 1px solid var(--border-subtle);
            width: {sb_width} !important;
            min-width: {sb_width} !important;
            max-width: {sb_width} !important;
            transition: width 320ms var(--ease-standard), min-width 320ms var(--ease-standard);
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            width: {sb_width} !important;
            padding: 0 !important;
            display: flex;
            flex-direction: column;
            min-height: 100vh;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding: {sb_pad} !important;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding: 0 !important;
        }}

        /* Sidebar radio styled like TBOTicketMVP sleek nav items */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 6px 10px;
            margin: 0;
            transition: all 150ms var(--ease-standard);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: #1F1F1F;
            border-color: #2A2A2A;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: #212121;
            border-color: #3D3D3D;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            font-size: 0.84rem;
            font-weight: 500;
            color: var(--text-primary);
        }}

        /* Full-width multi-pane workspace */
        .block-container {{
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            padding-left: 1.4rem;
            padding-right: 1.4rem;
            max-width: 1620px;
        }}

        /* Pure neutral scrollbars */
        ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
        ::-webkit-scrollbar-track {{ background: var(--bg-primary); }}
        ::-webkit-scrollbar-thumb {{ background: var(--border-subtle); border-radius: 3px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: var(--border-strong); }}

        /* Brand mark */
        .ap-brand {{
            display: flex;
            align-items: center;
            gap: 9px;
        }}
        .ap-brand-dot {{
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--status-success-text);
            animation: agentPulse 1.6s var(--ease-standard) infinite;
            flex-shrink: 0;
        }}
        .ap-brand-name {{
            font-size: 1.0rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            line-height: 1.1;
        }}
        .ap-brand-tag {{
            font-size: 0.67rem;
            color: var(--text-muted);
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}

        /* Header */
        .ap-header {{
            margin-bottom: 0.65rem;
            animation: apFadeIn 0.25s var(--ease-standard);
        }}
        .ap-title {{
            font-size: 1.52rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--text-primary);
            margin: 0 0 0.28rem 0;
            line-height: 1.2;
        }}
        .ap-subtitle-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-size: 0.75rem;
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

        /* Card with automatic brief shimmer loading sweep + staggered reveal */
        .ap-card {{
            position: relative;
            overflow: hidden;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            padding: 0.85rem 0.95rem;
            transition: border-color 180ms var(--ease-standard), background-color 180ms var(--ease-standard);
            animation: apFadeIn 0.55s var(--ease-standard) both;
        }}
        .ap-card::after {{
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(
                100deg,
                rgba(23,23,23,0) 20%,
                rgba(236,236,236,0.06) 50%,
                rgba(23,23,23,0) 80%
            );
            transform: translateX(-120%);
            animation: apCardShimmer 1.4s var(--ease-standard) 1 forwards;
            pointer-events: none;
        }}
        .ap-card:hover {{
            border-color: var(--border-strong);
        }}
        .ap-card-accent {{
            background: var(--status-success-bg);
            border: 1px solid var(--status-success-border);
        }}

        /* Staggered card figure reveal (calm skeleton pause -> smooth fade-in) */
        .ap-reveal {{
            opacity: 0;
            animation: apFigurePop 0.6s var(--ease-standard) forwards;
        }}
        .ap-d1 {{ animation-delay: 0.45s; }}
        .ap-d2 {{ animation-delay: 0.85s; }}
        .ap-d3 {{ animation-delay: 1.25s; }}
        .ap-d4 {{ animation-delay: 1.65s; }}
        .ap-d5 {{ animation-delay: 2.05s; }}

        .ap-pane-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.5rem;
            margin-bottom: 0.6rem;
            border-bottom: 1px solid var(--border-subtle);
        }}
        .ap-pane-title {{
            font-size: 0.78rem;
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

        .ap-section-label {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-bottom: 0.32rem;
        }}
        .ap-section-title {{
            font-size: 0.96rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
        }}
        .ap-muted {{
            color: var(--text-secondary);
            font-size: 0.82rem;
            line-height: 1.48;
        }}

        .ap-kpi-label {{
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.055em;
            color: var(--text-secondary);
            margin-bottom: 0.26rem;
        }}
        .ap-kpi-value {{
            font-size: 1.42rem;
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
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 0.24rem;
            font-variant-numeric: tabular-nums;
        }}

        .ap-badge {{
            display: inline-block;
            font-size: 0.69rem;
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
            transform-origin: left center;
            animation: apBarGrow 1.2s var(--ease-standard) 0.65s both;
        }}

        .ap-compare-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.36rem 0;
            border-bottom: 1px solid #222222;
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
        }}
        .ap-compare-row:last-child {{ border-bottom: none; }}
        .ap-compare-key {{ color: var(--text-secondary); }}
        .ap-compare-val {{ font-weight: 600; color: var(--text-primary); }}

        /* Pipeline diagram */
        .ap-pipeline {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
            padding: 0.95rem;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            margin: 0.6rem 0 1rem 0;
        }}
        .ap-pipe-step {{
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-btn);
            padding: 0.48rem 0.82rem;
            font-size: 0.83rem;
            font-weight: 600;
            color: var(--text-primary);
            opacity: 0;
            animation: apFigurePop 0.55s var(--ease-standard) forwards;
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

        .ap-disclaimer {{
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--border-strong);
            border-radius: var(--radius-btn);
            padding: 0.6rem 0.85rem;
            font-size: 0.76rem;
            color: var(--text-secondary);
            line-height: 1.45;
            margin-top: 0.6rem;
        }}

        /* Crisp TBOTicketMVP buttons */
        div.stButton > button {{
            background-color: var(--bg-elevated);
            color: var(--text-primary);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-btn);
            font-size: 0.8rem;
            font-weight: 500;
            padding: 0.38rem 0.6rem;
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

        /* Sidebar compact icon-rail button styling */
        section[data-testid="stSidebar"] div.stButton > button {{
            min-height: 34px;
            padding: {"0.35rem 0" if sidebar_collapsed else "0.35rem 0.55rem"};
            font-size: {"1.0rem" if sidebar_collapsed else "0.78rem"};
        }}

        @keyframes agentPulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.35; transform: scale(0.9); }}
        }}
        @keyframes apFadeIn {{
            from {{ opacity: 0; transform: translateY(4px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes apFigurePop {{
            from {{ opacity: 0; transform: translateY(5px); filter: blur(2px); }}
            to {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
        }}
        @keyframes apCardShimmer {{
            0% {{ transform: translateX(-120%); opacity: 1; }}
            100% {{ transform: translateX(120%); opacity: 0; }}
        }}
        @keyframes apBarGrow {{
            from {{ transform: scaleX(0); }}
            to {{ transform: scaleX(1); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row_animated(
    cards: list[dict[str, object]],
    animation_key: str,
) -> None:
    """Render 4 KPI cards with shimmer skeleton loading first, then sequential one-by-one reveal."""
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
            <div class="{card_cls}" id="card-{idx}">
              <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-dot" id="dot-{idx}"></span>
              </div>
              <div class="skel-wrap" id="skel-{idx}">
                <div class="skel-bar skel-lg"></div>
                <div class="skel-bar skel-sm"></div>
              </div>
              <div class="val-wrap hidden" id="valwrap-{idx}">
                <div class="{val_cls}" id="kpi-{idx}" {num_attr}
                     data-final="{value_text}"
                     data-prefix="{prefix}" data-suffix="{suffix}" data-decimals="{decimals}">
                  {value_text}
                </div>
                <div class="kpi-sub">{subtitle}</div>
              </div>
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
          height: 98px;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          transition: border-color 0.25s ease, background-color 0.25s ease;
        }}
        .kpi-card-accent.loaded {{
          background: {COLORS['accent_green_soft']};
          border-color: {COLORS['accent_green_border']};
        }}
        .kpi-top {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 6px;
        }}
        .kpi-label {{
          font-size: 10.5px;
          font-weight: 600;
          letter-spacing: 0.06em;
          text-transform: uppercase;
          color: {COLORS['text_secondary']};
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .kpi-dot {{
          width: 6px;
          height: 6px;
          border-radius: 999px;
          background: {COLORS['text_muted']};
          animation: dotPulse 0.9s ease-in-out infinite;
          flex-shrink: 0;
        }}
        .kpi-dot.done {{
          background: {COLORS['accent_green']};
          animation: none;
          opacity: 0.8;
        }}
        .skel-wrap {{
          display: flex;
          flex-direction: column;
          gap: 8px;
          margin-top: 4px;
        }}
        .skel-bar {{
          border-radius: 4px;
          background: linear-gradient(90deg, #212121 25%, #2E2E2E 50%, #212121 75%);
          background-size: 200% 100%;
          animation: shimmer 1.7s linear infinite;
        }}
        .skel-lg {{ height: 24px; width: 68%; }}
        .skel-sm {{ height: 11px; width: 86%; opacity: 0.7; }}
        .hidden {{ display: none; }}
        .val-wrap {{
          animation: popIn 0.48s cubic-bezier(0.4, 0, 0.2, 1) forwards;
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
          margin-top: 4px;
          font-variant-numeric: tabular-nums;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        @keyframes shimmer {{
          0% {{ background-position: 200% 0; }}
          100% {{ background-position: -200% 0; }}
        }}
        @keyframes dotPulse {{
          0%, 100% {{ opacity: 1; transform: scale(1); }}
          50% {{ opacity: 0.25; transform: scale(0.85); }}
        }}
        @keyframes popIn {{
          from {{ opacity: 0; transform: translateY(4px); }}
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
          const count = {len(cards)};
          const initialLoadMs = 680;
          const staggerMs = 520;

          function fmt(val, dec) {{
            return val.toLocaleString('en-GB', {{
              minimumFractionDigits: dec,
              maximumFractionDigits: dec
            }});
          }}

          function revealCard(idx) {{
            const card = document.getElementById('card-' + idx);
            const skel = document.getElementById('skel-' + idx);
            const wrap = document.getElementById('valwrap-' + idx);
            const dot = document.getElementById('dot-' + idx);
            const valEl = document.getElementById('kpi-' + idx);
            if (!skel || !wrap) return;

            skel.classList.add('hidden');
            wrap.classList.remove('hidden');
            card.classList.add('loaded');
            dot.classList.add('done');

            if (valEl && valEl.dataset.target !== undefined && valEl.dataset.target !== '') {{
              const target = parseFloat(valEl.dataset.target);
              const prefix = valEl.dataset.prefix || '';
              const suffix = valEl.dataset.suffix || '';
              const dec = parseInt(valEl.dataset.decimals || '2', 10);
              const dur = 720;
              const start = performance.now();
              function tick(now) {{
                const t = Math.min(1, (now - start) / dur);
                const ease = 1 - Math.pow(1 - t, 3);
                valEl.textContent = prefix + fmt(target * ease, dec) + suffix;
                if (t < 1) requestAnimationFrame(tick);
                else valEl.textContent = valEl.dataset.final;
              }}
              requestAnimationFrame(tick);
            }}
          }}

          for (let i = 0; i < count; i++) {{
            setTimeout(() => revealCard(i), initialLoadMs + i * staggerMs);
          }}
        }})();
      </script>
    </body>
    </html>
    """
    components.html(component_html, height=106, scrolling=False)


def render_staged_kv_card(
    title: str,
    badge: str,
    badge_tone: str,
    rows: list[tuple[str, str, str]],
    card_key: str,
    accent: bool = False,
    height: int = 168,
) -> None:
    """Render a card with brief shimmer loading followed by one-by-one row figure reveals.

    Each row tuple is `(label, formatted_value, value_tone)` where `value_tone` is
    `'default' | 'green' | 'red' | 'amber'`.
    """
    rows_json = json.dumps(rows)
    safe_title = html.escape(title)
    safe_badge = html.escape(badge)
    safe_key = html.escape(card_key)

    badge_styles = {
        "green": f"background:{COLORS['accent_green_soft']}; color:{COLORS['accent_green']}; border:1px solid {COLORS['accent_green_border']};",
        "amber": f"background:{COLORS['warn_bg']}; color:{COLORS['warn_amber']}; border:1px solid {COLORS['warn_border']};",
        "red": f"background:{COLORS['danger_soft']}; color:{COLORS['danger_red']}; border:1px solid {COLORS['danger_border']};",
        "muted": f"background:{COLORS['surface_alt']}; color:{COLORS['text_secondary']}; border:1px solid {COLORS['border']};",
    }
    b_style = badge_styles.get(badge_tone, badge_styles["muted"])
    card_bg = COLORS["accent_green_soft"] if accent else COLORS["surface"]
    card_bd = COLORS["accent_green_border"] if accent else COLORS["border"]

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
          overflow-x: hidden;
          overflow-y: auto;
        }}
        .box {{
          background: {card_bg};
          border: 1px solid {card_bd};
          border-radius: 8px;
          padding: 12px 14px;
          min-height: {height - 6}px;
          height: auto;
        }}
        .hdr {{
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 8px;
          padding-bottom: 6px;
          border-bottom: 1px solid {COLORS['border']};
        }}
        .ttl {{
          font-size: 10.5px;
          font-weight: 600;
          letter-spacing: 0.06em;
          text-transform: uppercase;
          color: {COLORS['text_secondary']};
        }}
        .bdg {{
          font-size: 10px;
          font-weight: 600;
          padding: 2px 7px;
          border-radius: 999px;
          {b_style}
        }}
        .row {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 8px;
          padding: 6px 0;
          border-bottom: 1px solid #222222;
          font-size: 12.5px;
          font-variant-numeric: tabular-nums;
        }}
        .row:last-child {{ border-bottom: none; }}
        .k {{ color: {COLORS['text_secondary']}; }}
        .v {{ font-weight: 600; color: {COLORS['text_primary']}; opacity: 0; transform: translateY(4px); transition: opacity 0.45s ease, transform 0.45s ease; text-align: right; }}
        .v.show {{ opacity: 1; transform: translateY(0); }}
        .v.green {{ color: {COLORS['accent_green']}; }}
        .v.red {{ color: {COLORS['danger_red']}; }}
        .v.amber {{ color: {COLORS['warn_amber']}; }}
        .sk {{
          display: inline-block;
          height: 12px;
          width: 72px;
          border-radius: 4px;
          background: linear-gradient(90deg, #212121 25%, #303030 50%, #212121 75%);
          background-size: 200% 100%;
          animation: sh 1.7s linear infinite;
        }}
        @keyframes sh {{
          0% {{ background-position: 200% 0; }}
          100% {{ background-position: -200% 0; }}
        }}
      </style>
    </head>
    <body>
      <div class="box" data-card-key="{safe_key}">
        <div class="hdr">
          <span class="ttl">{safe_title}</span>
          <span class="bdg">{safe_badge}</span>
        </div>
        <div id="rows"></div>
      </div>
      <script>
        (function() {{
          const rows = {rows_json};
          const container = document.getElementById('rows');
          rows.forEach((r, i) => {{
            const div = document.createElement('div');
            div.className = 'row';
            div.innerHTML = '<span class="k"></span><span id="sk-'+i+'" class="sk"></span><span id="vl-'+i+'" class="v ' + r[2] + '" style="display:none;"></span>';
            div.querySelector('.k').textContent = r[0];
            div.querySelector('#vl-'+i).textContent = r[1];
            container.appendChild(div);
          }});
          rows.forEach((_, i) => {{
            setTimeout(() => {{
              const sk = document.getElementById('sk-'+i);
              const vl = document.getElementById('vl-'+i);
              if (sk) sk.style.display = 'none';
              if (vl) {{
                vl.style.display = 'inline';
                requestAnimationFrame(() => vl.classList.add('show'));
              }}
            }}, 580 + i * 380);
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(comp_html, height=height, scrolling=False)


def render_streaming_pricing_brief(
    title: str,
    stages: list[str],
    narrative: str,
    bullets: list[str],
    stream_key: str,
    height: int = 320,
) -> None:
    """Render TBOTicketMVP-inspired staged thinking + calm word-by-word streaming card."""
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
        html, body {{
          background: transparent;
          font-family: 'Inter', system-ui, -apple-system, sans-serif;
          color: {COLORS['text_primary']};
          overflow-x: hidden;
          overflow-y: auto;
        }}
        ::-webkit-scrollbar {{ width: 5px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{ background: #2A2A2A; border-radius: 3px; }}
        .stream-box {{
          background: {COLORS['surface']};
          border: 1px solid {COLORS['border']};
          border-radius: 8px;
          padding: 14px 16px;
          min-height: {height - 6}px;
          height: auto;
          display: flex;
          flex-direction: column;
          justify-content: flex-start;
          gap: 10px;
        }}
        .stream-hdr {{
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 6px 10px;
          padding-bottom: 9px;
          border-bottom: 1px solid {COLORS['border']};
        }}
        .stream-title {{
          display: inline-flex;
          align-items: center;
          gap: 8px;
          font-size: 11px;
          font-weight: 600;
          letter-spacing: 0.055em;
          text-transform: uppercase;
          color: {COLORS['text_secondary']};
          line-height: 1.3;
        }}
        .pulse-dot {{
          width: 7px;
          height: 7px;
          border-radius: 999px;
          background: {COLORS['accent_green']};
          flex-shrink: 0;
          animation: pulse 1.5s cubic-bezier(0.4, 0, 0.2, 1) infinite;
        }}
        .pulse-dot.done {{ animation: none; opacity: 0.9; }}
        .stage-pill {{
          font-size: 10.5px;
          font-weight: 500;
          padding: 2px 9px;
          border-radius: 999px;
          background: {COLORS['surface_alt']};
          border: 1px solid {COLORS['border']};
          color: {COLORS['text_secondary']};
          white-space: nowrap;
          flex-shrink: 0;
        }}
        .stage-pill.done {{
          background: {COLORS['accent_green_soft']};
          border-color: {COLORS['accent_green_border']};
          color: {COLORS['accent_green']};
        }}
        .skel-lines {{
          display: flex;
          flex-direction: column;
          gap: 9px;
          padding: 4px 0;
        }}
        .skel-line {{
          height: 12px;
          border-radius: 4px;
          background: linear-gradient(90deg, #212121 25%, #2E2E2E 50%, #212121 75%);
          background-size: 200% 100%;
          animation: shimmer 1.7s linear infinite;
        }}
        .stream-body {{
          font-size: 13px;
          line-height: 1.58;
          color: {COLORS['text_primary']};
          display: none;
          word-break: break-word;
        }}
        .cursor {{
          display: inline-block;
          width: 2px;
          height: 13px;
          background: {COLORS['accent_green']};
          margin-left: 3px;
          vertical-align: -2px;
          animation: blink 0.95s cubic-bezier(0.4, 0, 0.2, 1) infinite;
        }}
        .bullet-list {{
          display: flex;
          flex-direction: column;
          gap: 7px;
        }}
        .bullet-item {{
          display: none;
          font-size: 12px;
          line-height: 1.48;
          color: {COLORS['text_secondary']};
          background: {COLORS['surface_alt']};
          border: 1px solid {COLORS['border']};
          border-radius: 6px;
          padding: 7px 10px;
          opacity: 0;
          transform: translateY(5px);
          transition: opacity 0.5s ease, transform 0.5s ease;
          word-break: break-word;
        }}
        .bullet-item.mounted {{ display: block; }}
        .bullet-item.visible {{ opacity: 1; transform: translateY(0); }}
        @keyframes pulse {{
          0%, 100% {{ opacity: 1; transform: scale(1); }}
          50% {{ opacity: 0.3; transform: scale(0.88); }}
        }}
        @keyframes blink {{
          0%, 100% {{ opacity: 1; }}
          50% {{ opacity: 0.12; }}
        }}
        @keyframes shimmer {{
          0% {{ background-position: 200% 0; }}
          100% {{ background-position: -200% 0; }}
        }}
      </style>
    </head>
    <body>
      <div class="stream-box" data-stream-key="{safe_key}">
        <div class="stream-hdr">
          <span class="stream-title"><span id="dot" class="pulse-dot"></span>{safe_title}</span>
          <span id="stage" class="stage-pill">Initialising...</span>
        </div>
        <div id="skels" class="skel-lines">
          <div class="skel-line" style="width:92%;"></div>
          <div class="skel-line" style="width:78%;"></div>
          <div class="skel-line" style="width:62%;"></div>
        </div>
        <div id="body" class="stream-body"><span id="text"></span><span id="cursor" class="cursor"></span></div>
        <div id="bullets" class="bullet-list"></div>
      </div>
      <script>
        (function() {{
          const stages = {stages_json};
          const narrative = {narrative_json};
          const bullets = {bullets_json};

          const dotEl = document.getElementById('dot');
          const stageEl = document.getElementById('stage');
          const skelsEl = document.getElementById('skels');
          const bodyEl = document.getElementById('body');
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
              setTimeout(runStages, 680);
            }} else {{
              skelsEl.style.display = 'none';
              bodyEl.style.display = 'block';
              stageEl.textContent = 'Streaming...';
              streamWords();
            }}
          }}

          const words = narrative.split(' ');
          let wIdx = 0;
          function streamWords() {{
            if (wIdx < words.length) {{
              textEl.textContent = words.slice(0, wIdx + 1).join(' ');
              wIdx += 1;
              const delay = 72 + Math.floor(Math.random() * 48);
              setTimeout(streamWords, delay);
            }} else {{
              cursorEl.style.display = 'none';
              dotEl.classList.add('done');
              stageEl.textContent = 'Ready';
              stageEl.classList.add('done');
              setTimeout(() => revealBullets(0), 260);
            }}
          }}

          function revealBullets(i) {{
            const items = bulletsEl.querySelectorAll('.bullet-item');
            if (i < items.length) {{
              items[i].classList.add('mounted');
              requestAnimationFrame(() => {{
                requestAnimationFrame(() => items[i].classList.add('visible'));
              }});
              setTimeout(() => revealBullets(i + 1), 480);
            }}
          }}

          runStages();
        }})();
      </script>
    </body>
    </html>
    """
    components.html(comp_html, height=height, scrolling=False)


def render_streaming_text_card(
    label: str,
    text: str,
    stream_key: str,
    tone: str = "neutral",
    height: int = 128,
) -> None:
    """Compact streaming text card with calm shimmer loading and word-by-word reveal."""
    text_json = json.dumps(text)
    safe_label = html.escape(label)
    safe_key = html.escape(stream_key)

    if tone == "warn":
        bg, bd, lbl_col = COLORS["warn_bg"], COLORS["warn_border"], COLORS["warn_amber"]
    else:
        bg, bd, lbl_col = COLORS["surface"], COLORS["border"], COLORS["text_muted"]

    comp_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
          background: transparent;
          font-family: 'Inter', system-ui, -apple-system, sans-serif;
          color: {COLORS['text_primary']};
          overflow-x: hidden;
          overflow-y: auto;
        }}
        .tbox {{
          background: {bg};
          border: 1px solid {bd};
          border-radius: 8px;
          padding: 12px 15px;
          min-height: {height - 6}px;
          height: auto;
        }}
        .lbl {{
          font-size: 10.5px;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.065em;
          color: {lbl_col};
          margin-bottom: 7px;
        }}
        .skw {{
          display: flex;
          flex-direction: column;
          gap: 8px;
          padding-top: 2px;
        }}
        .skb {{
          height: 11px;
          border-radius: 4px;
          background: linear-gradient(90deg, #212121 25%, #2E2E2E 50%, #212121 75%);
          background-size: 200% 100%;
          animation: sh 1.7s linear infinite;
        }}
        .txt {{
          display: none;
          font-size: 12.8px;
          line-height: 1.56;
          color: {COLORS['text_primary']};
          word-break: break-word;
        }}
        .cur {{
          display: inline-block;
          width: 2px;
          height: 12px;
          background: {COLORS['accent_green']};
          margin-left: 3px;
          vertical-align: -2px;
          animation: bl 0.95s ease infinite;
        }}
        @keyframes bl {{ 0%,100%{{opacity:1;}} 50%{{opacity:0.1;}} }}
        @keyframes sh {{ 0%{{background-position:200% 0;}} 100%{{background-position:-200% 0;}} }}
      </style>
    </head>
    <body>
      <div class="tbox" data-key="{safe_key}">
        <div class="lbl">{safe_label}</div>
        <div id="skw" class="skw">
          <div class="skb" style="width:94%;"></div>
          <div class="skb" style="width:74%;"></div>
        </div>
        <div id="txt" class="txt"><span id="t"></span><span id="c" class="cur"></span></div>
      </div>
      <script>
        (function() {{
          const words = {text_json}.split(' ');
          const skw = document.getElementById('skw');
          const txt = document.getElementById('txt');
          const t = document.getElementById('t');
          const c = document.getElementById('c');
          let i = 0;
          function step() {{
            if (i < words.length) {{
              t.textContent = words.slice(0, i + 1).join(' ');
              i++;
              setTimeout(step, 68 + Math.floor(Math.random() * 42));
            }} else {{
              c.style.display = 'none';
            }}
          }}
          setTimeout(() => {{
            skw.style.display = 'none';
            txt.style.display = 'block';
            step();
          }}, 600);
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
    """Render inventory meter with brief loading shimmer + animated progress bar reveal."""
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
        <div class="ap-card" style="margin-top: 0.55rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.28rem;">
            <span class="ap-section-label" style="margin:0;">Inventory (Simulated)</span>
            <span class="ap-badge {badge_cls}">{status_label}</span>
          </div>
          <div class="ap-kpi-value ap-reveal ap-d2" style="font-size:1.3rem;">{inv:,.0f} <span style="font-size:0.8rem; color:{COLORS['text_secondary']}; font-weight:500;">units</span></div>
          <div class="ap-meter-track">
            <div class="ap-meter-fill" style="width:{max(pct_remaining, 4.0 if inv > 0 else 0.0):.1f}%; background:{bar_color};"></div>
          </div>
          <div class="ap-reveal ap-d3" style="display:flex; justify-content:space-between; font-size:0.74rem; color:{COLORS['text_secondary']}; font-variant-numeric:tabular-nums;">
            <span>Sold: {sold:,.1f}</span>
            <span>Left: {stock_left:,.0f} ({pct_remaining:.0f}%)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_diagram() -> None:
    """Render staggered horizontal AdaptPrice ML pipeline diagram for the About page."""
    st.markdown(
        """
        <div class="ap-pipeline">
          <div class="ap-pipe-step" style="animation-delay:0.25s;">Data</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step" style="animation-delay:0.60s;">Feature Engineering</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step" style="animation-delay:0.95s;">Demand Model</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step" style="animation-delay:1.30s;">Price Optimiser</div>
          <div class="ap-pipe-arrow">&rarr;</div>
          <div class="ap-pipe-step ap-pipe-step-final" style="animation-delay:1.65s;">Recommended Price</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
