"""Page 7: Threat Intelligence / Anomaly Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from phishguard.batch_scanner import scan_urls_batch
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
            "https://paypa1-secure.attacker-verify.com/login",
            "https://bit.ly/3xSampleShort",
        ]
    )
    up_batch = st.file_uploader("Or upload a plain-text/CSV file with URLs (one URL per line or `url` column)", type=["txt", "csv"])
    batch_text = st.text_area("Paste URLs (one per line, analyzed offline without network calls, max 50)", value=default_batch, height=130)
    avail = get_available_url_models()
    if st.button("Run Offline Batch Triage", type="primary") and avail:
        urls_to_scan: list[str] = []
        if up_batch is not None:
            try:
                if up_batch.name.lower().endswith(".csv"):
                    up_df = pd.read_csv(up_batch)
                    col = "url" if "url" in up_df.columns else up_df.columns[0]
                    urls_to_scan = [str(v).strip() for v in up_df[col].dropna().tolist() if str(v).strip()]
                else:
                    urls_to_scan = [line.strip() for line in up_batch.getvalue().decode("utf-8", errors="ignore").splitlines() if line.strip()]
            except Exception as exc:
                st.error(f"Could not read uploaded batch file: {exc}")
                return
        else:
            urls_to_scan = [x.strip() for x in batch_text.splitlines() if x.strip()]

        model_key = "xgboost" if "xgboost" in avail else avail[0]
        try:
            rep = scan_urls_batch(urls_to_scan, model_key=model_key, alpha=0.05, max_urls=50)
        except ValueError as err:
            st.error(str(err))
            return

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Submitted / Valid", f"{rep.total_submitted} / {rep.valid_count}")
        b2.metric("Predicted Phishing", str(rep.predicted_phishing_count))
        b3.metric("BrandShield Flagged", str(rep.brandshield_flagged_count))
        b4.metric("Structural Outliers", str(rep.anomaly_outlier_count))

        st.dataframe(rep.results_df, hide_index=True, width="stretch")
        st.download_button(
            "Download Batch Triage Results (.csv)",
            data=rep.results_df.to_csv(index=False),
            file_name="phishguard_batch_triage.csv",
            mime="text/csv",
        )
