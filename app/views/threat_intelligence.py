"""Page 7: Threat Intelligence / Anomaly Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from phishguard.inference import scan_url
from ui_utils import figure_path, get_available_url_models, load_json_report


def render() -> None:
    st.markdown(
        """
        <div class="pg-banner">
            <span class="pg-eyebrow">Unsupervised Outlier Analysis · Isolation Forest</span>
            <h2>Threat Intelligence &amp; <span class="pg-hl">Anomaly Quadrants</span></h2>
            <p>Distinguishing structurally unusual URLs (unsupervised outliers) from malicious phishing intent (supervised classification).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    anom = load_json_report("anomaly_evaluation.json")
    if not anom:
        st.info("Anomaly analysis not yet generated. Run `python -m phishguard.anomaly`.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Anomaly Rate", f"{anom['overall_anomaly_rate']:.2%}", f"Contamination={anom['contamination']}")
    c2.metric("Phishing Anomaly Rate", f"{anom['phishing_anomaly_rate']:.2%}", f"Mean Score: {anom['mean_anomaly_score_phishing']:+.4f}")
    c3.metric("Legitimate Anomaly Rate", f"{anom['legitimate_anomaly_rate']:.2%}", f"Mean Score: {anom['mean_anomaly_score_legitimate']:+.4f}")
    c4.metric("Anomalous Legit Cases", f"{anom['quadrants']['anomalous_legitimate']:,}", "Rare structure != Phishing")

    st.info(anom["interpretation"])

    col1, col2 = st.columns(2)
    p_dist = figure_path("anomaly_score_distribution.png")
    p_quad = figure_path("anomaly_vs_phishing_quadrants.png")
    with col1:
        if p_dist:
            st.image(str(p_dist), caption="Isolation Forest Anomaly Score Distribution", width="stretch")
    with col2:
        if p_quad:
            st.image(str(p_quad), caption="Anomaly vs. Phishing Quadrants (Held-Out Test)", width="stretch")

    st.divider()
    st.subheader("Offline Batch URL Triage & Anomaly Quadrant Inspector")
    default_batch = "\n".join(
        [
            "https://www.southbankmosaics.com",
            "https://docs.python.org/3/library/urllib.parse.html?highlight=urlparse#urllib.parse.urlparse",
            "http://43.134.167.94/servicelogin?passive=1209600&continue=https://accounts.google.com/",
            "https://srkacha.duckdns.org/opp/gov%20tele/my-gov/restore/?session=99812&verify=1",
            "http://www.teramill.com",
        ]
    )
    batch_text = st.text_area("Paste URLs (one per line, analyzed offline without network calls)", value=default_batch, height=130)
    avail = get_available_url_models()
    if st.button("Run Offline Batch Triage", type="primary") and avail:
        model_key = "xgboost" if "xgboost" in avail else avail[0]
        rows = []
        for line in [x.strip() for x in batch_text.splitlines() if x.strip()]:
            try:
                r = scan_url(line, model_key=model_key, alpha=0.05, compute_shap=False)
                quad = (
                    f"{'Anomalous' if r.is_structural_anomaly else 'Normal'} & {r.predicted_class_name}"
                )
                rows.append(
                    {
                        "URL": line,
                        "Valid": True,
                        "Prediction": r.predicted_class_name,
                        "Risk (0-100)": r.risk_score_0_100,
                        "Conformal Set": r.conformal_set_label,
                        "Anomaly Score": round(r.anomaly_score, 4),
                        "Structural Outlier": r.is_structural_anomaly,
                        "Quadrant": quad,
                    }
                )
            except ValueError as err:
                rows.append(
                    {
                        "URL": line,
                        "Valid": False,
                        "Prediction": f"Invalid: {err}",
                        "Risk (0-100)": None,
                        "Conformal Set": "-",
                        "Anomaly Score": None,
                        "Structural Outlier": None,
                        "Quadrant": "Rejected",
                    }
                )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
