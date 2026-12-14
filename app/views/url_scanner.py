"""Page 2: Live Safe URL Scanner (URL-Only Scan & Secure Hybrid Scan)."""

from __future__ import annotations

from urllib.parse import urlparse

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from phishguard.audit_export import build_scan_audit_markdown, serialize_audit_json
from phishguard.brandshield import BrandShieldResult, load_brand_registry
from phishguard.explainability import plot_local_waterfall
from phishguard.features import URL_ONLY_FEATURES
from phishguard.inference import HybridScanResult, ScanResult, scan_url, scan_url_hybrid
from phishguard.modeling import MODEL_DISPLAY_NAMES
from phishguard.url_forensics import URLForensicsReport, analyze_url_forensics
from ui_utils import get_available_hybrid_models, get_available_url_models

SAMPLE_URLS: dict[str, str] = {
    "Legitimate — Root Domain (Southbank)": "https://www.southbankmosaics.com",
    "Legitimate — Official Brand (PayPal)": "https://www.paypal.com",
    "Shift Demo — Deep Academic Path": "https://www.ox.ac.uk/admissions/undergraduate/courses/computer-science",
    "Suspicious — Raw IP + Login Query": "http://43.134.167.94/servicelogin?passive=1209600&continue=https://accounts.google.com/",
    "BrandShield — Lookalike Impersonation": "https://paypa1-secure.attacker-verify.com/login",
}


def _render_brandshield_section(bs: BrandShieldResult | None) -> None:
    """Render independent rule-based BrandShield analysis in both URL-only and Hybrid modes."""
    if bs is None:
        return
    st.divider()
    st.subheader("BrandShield — Brand Impersonation & Lookalike Domain Analysis")
    st.caption("Independent rule-based intelligence layer (does not modify ML features, probabilities, or conformal sets).")

    b1, b2, b3, b4 = st.columns(4)
    brand_txt = bs.detected_brand if bs.detected_brand else "None Detected"
    if bs.is_official_domain:
        brand_txt = f"{bs.detected_brand} (Official)"
    b1.metric("Potentially Impersonated Brand", brand_txt, f"Host: {bs.hostname or '-'}")
    b2.metric("Actual Registrable Domain", bs.registrable_domain or "-", f"Subdomain: {bs.subdomain or '(none)'}")
    sim_txt = f"{bs.similarity_score:.1%}" if bs.similarity_score is not None else "N/A"
    b3.metric("Domain Similarity Score", sim_txt, "Levenshtein / Token Match")
    b4.metric("BrandShield Risk Level", bs.risk_level, f"{len(bs.detected_techniques)} technique(s)")

    if bs.risk_level == "High":
        st.error(f"**{bs.summary}**")
    elif bs.risk_level == "Medium":
        st.warning(f"**{bs.summary}**")
    else:
        st.info(f"**{bs.summary}**")

    if bs.detected_techniques:
        st.markdown("**Detected Impersonation Techniques:** " + ", ".join(f"`{t}`" for t in bs.detected_techniques))
    if bs.suspicious_keywords_found:
        st.markdown("**Sensitive Keywords Found:** " + ", ".join(f"`{k}`" for k in bs.suspicious_keywords_found))

    with st.expander("BrandShield Evidence & Verification Details", expanded=(bs.risk_level != "Low")):
        for item in bs.evidence:
            st.markdown(f"- {item}")
        st.caption(bs.disclaimer)


def _render_shift_notice(shift_status: str, url_str: str) -> None:
    if shift_status == "in_distribution":
        st.caption("Distribution Check: Input URL matches the root-domain lexical support of UCI PhiUSIIL (`in_distribution`).")
    elif shift_status == "path_distribution_shift":
        st.info(
            "**Distribution Shift Advisory (`path_distribution_shift`):** In the official UCI PhiUSIIL dataset, "
            "**0.00%** of legitimate URLs contain a URL path (`/`), compared to **59.86%** of phishing URLs. "
            "A URL path is **not** proof of phishing, but deep legitimate application paths lie outside the legitimate "
            "training support (violating conformal exchangeability) and may receive elevated lexical risk scores."
        )
    elif shift_status == "out_of_distribution":
        st.warning(
            "**Out-of-Distribution Advisory (`out_of_distribution`):** Isolation Forest flagged this URL's lexical "
            "profile as structurally unusual relative to training data. Treat point probabilities and conformal bounds cautiously."
        )
    elif shift_status == "webpage_fetch_unavailable":
        st.warning(
            "**Webpage Retrieval Unavailable:** Static HTML inspection did not succeed. A failed webpage fetch is "
            "**not** treated as evidence of phishing; switch to URL-Only Scan for lexical screening."
        )


def _render_url_only_view(url_input: str, avail_url: list[str]) -> None:
    ctrl_col, opt_col1, opt_col2 = st.columns([2.4, 1.2, 1.0])
    with ctrl_col:
        url_val = st.text_input(
            "Enter URL to Analyze (http:// or https://)",
            key="scanner_url_input",
            placeholder="https://example.com",
        )
    with opt_col1:
        default_idx = avail_url.index("xgboost") if "xgboost" in avail_url else 0
        model_key = st.selectbox(
            "Trained URL-Only Model",
            options=avail_url,
            index=default_idx,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )
    with opt_col2:
        alpha = st.slider(
            "Conformal alpha (1 - alpha target coverage)",
            min_value=0.01,
            max_value=0.25,
            value=0.05,
            step=0.01,
        )

    sub_c1, sub_c2, sub_c3 = st.columns([1, 1, 2])
    with sub_c1:
        mondrian = st.checkbox("Class-Conditional (Mondrian) Conformal", value=False)
    with sub_c2:
        compute_shap = st.checkbox("Compute Local SHAP Explanation", value=True)
    with sub_c3:
        scan_clicked = st.button("Analyze URL Safely (URL-Only)", type="primary", width="stretch")

    if not scan_clicked and not url_val:
        return

    try:
        res = scan_url(
            raw_url=url_val,
            model_key=model_key,
            alpha=float(alpha),
            mondrian=bool(mondrian),
            compute_shap=bool(compute_shap),
        )
    except ValueError as err:
        st.error(f"URL Validation Failed: {err}")
        return
    except Exception as exc:
        st.error(f"Inference error: {exc}")
        return

    st.divider()
    badge_cls = "pg-badge-risk" if res.predicted_label == 0 else "pg-badge-warn"
    verdict_note = (
        "Model Prediction: PHISHING (Class 0)"
        if res.predicted_label == 0
        else "Model Prediction: LEGITIMATE (Class 1 — Not a Security Guarantee)"
    )
    st.markdown(
        f"**Mode:** `URL-Only (19 Features)` &nbsp;|&nbsp; **Model:** `{res.model_display_name}` &nbsp;|&nbsp; "
        f"**Parsed Host:** `{res.validation.hostname}` &nbsp;|&nbsp; "
        f"<span class='{badge_cls}'>{verdict_note}</span>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calibrated Risk Score (0-100)", f"{res.risk_score_0_100:.1f} / 100", res.risk_tier)
    m2.metric("Raw Model P(Phishing)", f"{res.raw_prob_phishing:.2%}", f"Calibrated: {res.calibrated_prob_phishing:.2%}")
    m3.metric(f"Conformal Set (alpha={res.conformal_alpha:.2f})", res.conformal_set_label, res.conformal_status)
    m4.metric(
        "Isolation Forest Anomaly",
        "Structural Outlier" if res.is_structural_anomaly else "Structurally Normal",
        f"Score: {res.anomaly_score:+.4f}",
    )

    st.progress(min(max(res.risk_score_0_100 / 100.0, 0.0), 1.0))
    st.caption(
        "Reliability Note: Model probabilities are empirical scores, not guaranteed confidence values. "
        "A Legitimate prediction indicates similarity to legitimate training records, not a guarantee that a site is safe. "
        f"Under exchangeability with the calibration partition, conformal set {res.conformal_set_label} targets {(1 - res.conformal_alpha):.0%} marginal coverage."
    )
    _render_shift_notice(res.distribution_shift_status, res.validation.normalized_url)
    _render_brandshield_section(res.brandshield)

    forensics = analyze_url_forensics(res.validation.normalized_url)
    _render_forensics_and_export(res, forensics, key_prefix="url_only")
    _record_scan_history(res, mode_label="URL-Only")

    tab_shap, tab_feats = st.tabs(["SHAP Local Explanation", "Extracted 19 URL-Only Features"])
    with tab_shap:
        if compute_shap and res.shap_explanation:
            contribs = res.shap_explanation["contributions"]
            c_left, c_right = st.columns([1.25, 1.0])
            with c_left:
                fig = plot_local_waterfall(contribs, title=f"SHAP Feature Contributions ({res.model_display_name})")
                st.pyplot(fig, width="stretch", clear_figure=True)
                plt.close(fig)
            with c_right:
                st.markdown(f"**Explainer:** `{res.shap_explanation['explainer_type']}`")
                df_c = pd.DataFrame(contribs)[["feature", "value", "shap_phishing", "direction"]]
                df_c.columns = ["Feature", "Value", "SHAP (Phishing +)", "Influence"]
                st.dataframe(df_c, hide_index=True, width="stretch", height=400)
        else:
            st.info("Enable 'Compute Local SHAP Explanation' above to inspect feature contributions.")

    with tab_feats:
        feat_long = pd.DataFrame(
            {
                "Feature": list(res.features_df.columns),
                "Extracted Value": [res.features_df.iloc[0][c] for c in res.features_df.columns],
            }
        )
        st.dataframe(feat_long, hide_index=True, width="stretch")


def _render_hybrid_view(avail_hybrid: list[str]) -> None:
    st.warning(
        "**Explicit Hybrid Opt-In Notice:** Hybrid mode performs a hardened, read-only static HTML GET request "
        "(strict SSRF IP/DNS-rebinding blocks, no JS execution, no cookies, max 3 validated redirects, 1.5 MB HTML cap). "
        "It uses the dedicated **46-feature Hybrid model** (`models/hybrid/`), never fabricated defaults."
    )
    if not avail_hybrid:
        st.error("No trained Hybrid models found in `models/hybrid/`. Run `python -m phishguard.hybrid_modeling`.")
        return

    ctrl_col, opt_col1, opt_col2 = st.columns([2.4, 1.2, 1.0])
    with ctrl_col:
        url_val = st.text_input(
            "Enter URL for Hybrid Scan (http:// or https://)",
            key="scanner_url_input",
            placeholder="https://example.com",
        )
    with opt_col1:
        default_idx = avail_hybrid.index("xgboost") if "xgboost" in avail_hybrid else 0
        model_key = st.selectbox(
            "Trained Hybrid Model (46 Features)",
            options=avail_hybrid,
            index=default_idx,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )
    with opt_col2:
        alpha = st.slider(
            "Hybrid Conformal alpha",
            min_value=0.01,
            max_value=0.25,
            value=0.05,
            step=0.01,
        )

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        mondrian = st.checkbox("Hybrid Mondrian Conformal", value=False)
    with c2:
        compute_shap = st.checkbox("Compute 46-Feature Hybrid SHAP", value=True)
    with c3:
        run_hybrid = st.button("Fetch Static HTML & Run Hybrid Scan", type="primary", width="stretch")

    if not run_hybrid:
        st.info("Click **Fetch Static HTML & Run Hybrid Scan** when you explicitly want PhishGuard AI to retrieve static HTML.")
        return

    with st.spinner("Validating DNS/IPs, fetching static HTML safely, and running 46-feature Hybrid model..."):
        try:
            res = scan_url_hybrid(
                raw_url=url_val,
                model_key=model_key,
                alpha=float(alpha),
                mondrian=bool(mondrian),
                compute_shap=bool(compute_shap),
            )
        except ValueError as err:
            st.error(f"URL Validation Failed: {err}")
            return

    fetch = res.extraction.fetch_result
    st.divider()
    st.subheader("Webpage Retrieval Status")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Fetch Status", "Succeeded" if fetch.success else "Blocked / Failed", f"HTTP {fetch.http_status}" if fetch.http_status else "No HTTP Response")
    f2.metric("Observed Redirects", str(fetch.redirect_count), "Same Host" if fetch.self_redirect else ("Cross-Host" if fetch.had_redirect else "None"))
    f3.metric("Content-Type", fetch.content_type or "-", f"{fetch.bytes_read:,} bytes")
    f4.metric("Distribution Status", res.distribution_shift_status)

    if not res.hybrid_available:
        st.error(
            f"**Hybrid Prediction Unavailable:** {res.unavailable_reason}\n\n"
            "Missing webpage features are **never** fabricated with zeros. Switch to **URL-Only Scan** above to evaluate this URL lexically."
        )
        _render_shift_notice("webpage_fetch_unavailable", res.validation.normalized_url)
        _render_brandshield_section(res.brandshield)
        with st.expander("Inspect URL-Only Features Extracted Prior to Fetch"):
            st.dataframe(
                pd.DataFrame(
                    [{"Feature": k, "Value": v} for k, v in res.extraction.url_features.items()]
                ),
                hide_index=True,
                width="stretch",
            )
        return

    badge_cls = "pg-badge-risk" if res.predicted_label == 0 else "pg-badge-warn"
    verdict_note = (
        "Hybrid Prediction: PHISHING (Class 0)"
        if res.predicted_label == 0
        else "Hybrid Prediction: LEGITIMATE (Class 1 — Not a Security Guarantee)"
    )
    st.markdown(
        f"**Mode:** `Hybrid (19 URL + 27 HTML)` &nbsp;|&nbsp; **Model:** `{res.model_display_name}` &nbsp;|&nbsp; "
        f"<span class='{badge_cls}'>{verdict_note}</span>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hybrid Risk Score (0-100)", f"{res.risk_score_0_100:.1f} / 100" if res.risk_score_0_100 is not None else "N/A", res.risk_tier or "-")
    m2.metric("Raw Hybrid P(Phishing)", f"{res.raw_prob_phishing:.2%}", f"Calibrated: {res.calibrated_prob_phishing:.2%}" if res.calibrated_prob_phishing is not None else "Uncalibrated")
    m3.metric(f"Hybrid Conformal Set (a={res.conformal_alpha:.2f})", res.conformal_set_label, res.conformal_status)
    m4.metric("URL Anomaly (Isolation Forest)", "Structural Outlier" if res.is_structural_anomaly else "Structurally Normal", f"Score: {res.anomaly_score:+.4f}")

    st.caption(
        "Safety & Reliability Note: Hybrid mode parses static HTML without executing JavaScript. "
        "Conformal coverage guarantees assume exchangeability with the UCI PhiUSIIL calibration partition and do not transfer automatically across shifted live populations."
    )
    _render_shift_notice(res.distribution_shift_status, res.validation.normalized_url)
    _render_brandshield_section(res.brandshield)

    forensics = analyze_url_forensics(res.validation.normalized_url)
    _render_forensics_and_export(res, forensics, key_prefix="hybrid")
    _record_scan_history(res, mode_label="Hybrid")

    t_shap, t_url, t_web, t_miss = st.tabs([
        "Hybrid SHAP Explanation (46 Features)",
        "19 URL Features",
        "27 Webpage HTML Features",
        "Excluded / Unavailable Features",
    ])
    with t_shap:
        if compute_shap and res.shap_explanation:
            contribs = res.shap_explanation["contributions"]
            c_l, c_r = st.columns([1.25, 1.0])
            with c_l:
                fig = plot_local_waterfall(contribs, title=f"Hybrid SHAP Contributions ({res.model_display_name})")
                st.pyplot(fig, width="stretch", clear_figure=True)
                plt.close(fig)
            with c_r:
                df_c = pd.DataFrame(contribs)[["feature", "source", "value", "shap_phishing", "direction"]]
                df_c.columns = ["Feature", "Source", "Value", "SHAP (Phishing +)", "Influence"]
                st.dataframe(df_c, hide_index=True, width="stretch", height=400)
        else:
            st.info("Enable 'Compute 46-Feature Hybrid SHAP' to inspect feature attributions.")

    with t_url:
        st.dataframe(
            pd.DataFrame([{"Feature": k, "Value": v} for k, v in res.extraction.url_features.items()]),
            hide_index=True,
            width="stretch",
        )
    with t_web:
        st.dataframe(
            pd.DataFrame([{"Webpage Feature": k, "Value": v} for k, v in (res.extraction.webpage_features or {}).items()]),
            hide_index=True,
            width="stretch",
        )
    with t_miss:
        st.dataframe(
            pd.DataFrame([{"Feature": k, "Exclusion / Unavailable Reason": v} for k, v in res.extraction.unavailable_features.items()]),
            hide_index=True,
            width="stretch",
        )


def _render_forensics_and_export(
    res: ScanResult | HybridScanResult,
    forensics: URLForensicsReport,
    key_prefix: str,
) -> None:
    """Display auxiliary lexical/entropy forensics, audit download buttons, and monitored brand registry."""
    st.divider()
    st.subheader("URL Lexical Forensics & Audit Export")
    fx1, fx2, fx3, fx4 = st.columns(4)
    fx1.metric("Host Shannon Entropy", f"{forensics.hostname_entropy:.2f} bits")
    fx2.metric("Path Depth / Queries", f"{forensics.path_depth} / {forensics.query_param_count}")
    fx3.metric("URL Shortener", "Yes" if forensics.is_url_shortener else "No")
    fx4.metric("Non-Standard Port / @", f"{'Port ' + str(forensics.explicit_port) if forensics.has_non_standard_port else 'Std'} / {'@' if forensics.has_userinfo_at else 'None'}")

    for note in forensics.findings:
        st.caption(f"Forensic Check: {note}")

    dl1, dl2, _ = st.columns([1.1, 1.1, 1.8])
    dl1.download_button(
        "Download Audit Report (.md)",
        data=build_scan_audit_markdown(res, forensics),
        file_name=f"phishguard_audit_{key_prefix}.md",
        mime="text/markdown",
        key=f"dl_md_{key_prefix}",
        width="stretch",
    )
    dl2.download_button(
        "Download Audit Payload (.json)",
        data=serialize_audit_json(res, forensics),
        file_name=f"phishguard_audit_{key_prefix}.json",
        mime="application/json",
        key=f"dl_json_{key_prefix}",
        width="stretch",
    )

    with st.expander("View BrandShield Monitored Brand Registry"):
        reg = load_brand_registry()
        reg_df = pd.DataFrame(
            [
                {
                    "Brand": entry.canonical_name,
                    "Tokens": ", ".join(entry.brand_tokens),
                    "Official Registrable Domains": ", ".join(sorted(entry.official_domains)),
                }
                for entry in sorted(reg.brands, key=lambda b: b.canonical_name.lower())
            ]
        )
        st.dataframe(reg_df, hide_index=True, width="stretch", height=240)


def _record_scan_history(res: ScanResult | HybridScanResult, mode_label: str) -> None:
    """Append summary of the latest scan to in-session Streamlit history (capped at 15 entries)."""
    hist = st.session_state.setdefault("scan_history", [])
    entry = {
        "Mode": mode_label,
        "URL": res.validation.normalized_url,
        "Model": res.model_display_name,
        "Prediction": res.predicted_class_name,
        "Risk (0-100)": round(float(res.risk_score_0_100), 1) if res.risk_score_0_100 is not None else None,
        "BrandShield": res.brandshield.risk_level if res.brandshield else "Low",
    }
    if not hist or hist[0]["URL"] != entry["URL"] or hist[0]["Mode"] != entry["Mode"] or hist[0]["Model"] != entry["Model"]:
        hist.insert(0, entry)
        del hist[15:]


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">Pipeline A (URL-Only) &amp; Pipeline C (Secure Hybrid)</span>
            <h2>Live Safe <span class="pg-hl">URL &amp; Hybrid Scanner</span></h2>
            <p>Choose offline lexical URL-only inspection or explicit SSRF-hardened static HTML + URL hybrid scanning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    avail_url = get_available_url_models()
    avail_hybrid = get_available_hybrid_models()
    if not avail_url:
        st.error("No trained URL-only models found in `models/url_only/`. Run `python -m phishguard.modeling` first.")
        return

    if "scanner_url_input" not in st.session_state:
        st.session_state["scanner_url_input"] = SAMPLE_URLS["Suspicious — Raw IP + Login Query"]

    st.caption("Quick Test Samples:")
    preset_cols = st.columns(len(SAMPLE_URLS))
    for col, (label, sample_u) in zip(preset_cols, SAMPLE_URLS.items()):
        short_lbl = label.split("—")[1].strip()
        if col.button(short_lbl, key=f"preset_{short_lbl}", width="stretch"):
            st.session_state["scanner_url_input"] = sample_u

    scan_mode = st.radio(
        "Scan Mode",
        options=["URL-only Scan", "Hybrid Scan (URL + Safe Static HTML)"],
        horizontal=True,
    )

    if scan_mode == "URL-only Scan":
        _render_url_only_view(st.session_state["scanner_url_input"], avail_url)
    else:
        _render_hybrid_view(avail_hybrid)

    if st.session_state.get("scan_history"):
        with st.expander("Recent Session Scan Log"):
            st.dataframe(pd.DataFrame(st.session_state["scan_history"]), hide_index=True, width="stretch")
