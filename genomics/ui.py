"""Streamlit views for research analysis and model evaluation."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from . import cohort, embeddings, evidence
from .models import CLASSIFIERS, FOREST, FUSION, train_tabular

PALETTE = ["#128578", "#6456ba", "#c56b32", "#2176b5", "#b4557d", "#637942"]


def color(field):
    return alt.Color(f"{field}:N", scale=alt.Scale(range=PALETTE))


def csv_download(label, frame, filename):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv")


def scatter(points, group, horizontal="PC1", vertical="PC2"):
    chart = alt.Chart(points).mark_circle(size=60, opacity=0.74).encode(
        x=alt.X(f"{horizontal}:Q", scale=alt.Scale(zero=False)),
        y=alt.Y(f"{vertical}:Q", scale=alt.Scale(zero=False)), color=color(group),
        tooltip=["sample_id:N", f"{group}:N", f"{horizontal}:Q", f"{vertical}:Q"],
    ).properties(height=370).interactive()
    st.altair_chart(chart, use_container_width=True)


def cohort_view(frame, source):
    st.header("Cohort explorer")
    st.caption(source)
    labels = sorted(frame.cancer_type.unique())
    active = st.multiselect("Cancer types", labels, default=labels)
    filtered = frame[frame.cancer_type.isin(active)]
    if filtered.empty:
        st.info("Select a cancer type to view its samples.")
        return

    features = cohort.feature_columns(filtered)
    a, b, c = st.columns(3)
    a.metric("Samples", f"{len(filtered):,}")
    b.metric("Cancer types", len(active))
    c.metric("Omics features", len(features))

    overview, survival, mutations = st.tabs(["Overview", "Survival", "Mutations"])
    with overview:
        counts = filtered.cancer_type.value_counts().rename("Samples").rename_axis(
            "Cancer type"
        ).reset_index()
        st.altair_chart(alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(x=alt.X("Cancer type:N", sort="-y"), y="Samples:Q",
                                color=color("Cancer type").legend(None),
                                tooltip=["Cancer type:N", "Samples:Q"])
                        .properties(height=240), use_container_width=True)
        if features:
            coverage = pd.DataFrame({
                "Modality": [cohort.MODALITIES[name.partition("_")[0]] for name in features],
                "Missing": filtered[features].isna().mean().to_numpy(),
            }).groupby("Modality", sort=False).agg(
                Features=("Missing", "size"), Missing_fraction=("Missing", "mean")
            )
            st.subheader("Data quality")
            st.dataframe(coverage.style.format({"Missing_fraction": "{:.1%}"}),
                         use_container_width=True)
            if st.checkbox("Show cohort PCA"):
                pca_view(filtered, features)
        with st.expander("Preview cohort CSV"):
            preview = ["sample_id", "cancer_type"] + [
                column for column in cohort.SURVIVAL if column in filtered
            ] + features[:10]
            st.dataframe(filtered.loc[:, preview].head(30), hide_index=True, use_container_width=True)
        csv_download("Export filtered cohort", filtered, "filtered_cohort.csv")

    with survival:
        survival_view(filtered, active)
    with mutations:
        mutation_view(filtered, active, features)


def pca_view(frame, features):
    data = frame if len(frame) <= 4000 else frame.sample(4000, random_state=2026)
    usable = [column for column in features if data[column].nunique() > 1]
    if len(usable) < 2 or len(data) < 2:
        st.info("PCA needs two variable features and at least two samples.")
        return
    values = SimpleImputer(strategy="median").fit_transform(data[usable])
    scale = np.abs(values).max(axis=0)
    model = PCA(n_components=2)
    reduced = model.fit_transform(StandardScaler().fit_transform(values / scale))
    points = data.loc[:, ["sample_id", "cancer_type"]].assign(
        PC1=reduced[:, 0], PC2=reduced[:, 1]
    )
    scatter(points, "cancer_type")
    explained = model.explained_variance_ratio_.sum()
    st.caption(f"The first two PCs explain {explained:.1%} of variance in {len(data):,} plotted samples.")


def survival_view(frame, active):
    try:
        complete = cohort.survival_data(frame)
    except ValueError as error:
        st.info(str(error))
        return
    curves = pd.concat([
        cohort.kaplan_meier(group).assign(Cohort=key)
        for key, group in complete.groupby("cancer_type")
    ], ignore_index=True)
    ordered = curves.assign(Order=np.arange(len(curves)))
    chart_data = alt.Data(values=ordered.to_dict("records"))
    graph = alt.Chart(chart_data).mark_line(interpolate="step-after").encode(
        x=alt.X("Months:Q", title="Follow-up (months)"),
        y=alt.Y("Survival:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=color("Cohort"),
        order=alt.Order("Order:Q"),
        tooltip=["Cohort:N", "Months:Q", alt.Tooltip("Survival:Q", format=".1%"),
                 "At risk:Q", "Events:Q", "Censored:Q"],
    ).properties(height=360)
    st.altair_chart(graph, use_container_width=True)
    omitted = len(frame) - len(complete)
    st.caption(f"Kaplan–Meier estimates. {omitted:,} samples omitted for missing follow-up or event status.")
    selected = st.multiselect("Log-rank comparison", active, default=active[:2], max_selections=2)
    if len(selected) == 2:
        try:
            groups = [complete.loc[complete.cancer_type.eq(label)] for label in selected]
            value = cohort.log_rank(*groups)
            st.metric("Unadjusted log-rank p-value", f"{value:.4g}")
        except ValueError as error:
            st.info(str(error))
    csv_download("Export survival estimates", curves, "survival_estimates.csv")


def mutation_view(frame, labels, features):
    eligible = [name for name in features if name.startswith("mut_")]
    if not eligible or len(labels) < 2:
        st.info("Select at least two cancer types and include a binary mut_ feature.")
        return
    feature = st.selectbox("Mutation feature", eligible)
    selected = st.multiselect("Mutation comparison", labels, default=labels[:2], max_selections=2)
    if len(selected) == 2:
        try:
            table, odds, p_value = cohort.mutation_association(frame, feature, *selected)
        except ValueError as error:
            st.info(str(error))
            return
        a, b = st.columns(2)
        a.metric("Odds ratio", f"{odds:.4g}" if not np.isnan(odds) else "Undefined")
        b.metric("Fisher’s exact p-value", f"{p_value:.4g}")
        st.dataframe(table, use_container_width=True)
        st.caption("The odds ratio compares the first selected cancer type with the second. "
                   "Samples with missing mutation values are excluded.")


def models_view(frame, source_key):
    st.header("Model lab")
    st.write("Train classifiers from any CSV columns. Numeric and text features are handled automatically.")
    target = st.selectbox("Target column", list(frame.columns),
                          index=(list(frame.columns).index("cancer_type")
                                 if "cancer_type" in frame.columns else len(frame.columns) - 1))
    id_options = ["No ID column"] + [column for column in frame.columns if column != target]
    id_choice = st.selectbox("Optional ID column", id_options,
                             index=(id_options.index("sample_id") if "sample_id" in id_options else 0))
    id_column = None if id_choice == "No ID column" else id_choice
    epochs = st.slider("PyTorch training epochs", 4, 50, 18)
    signature = (source_key, target, id_column, epochs)
    if st.button("Train and compare models", type="primary"):
        st.session_state.pop("experiment", None)
        try:
            with st.spinner("Training on the 75% split…"):
                result = train_tabular(frame, target, id_column=id_column, epochs=epochs)
            st.session_state.experiment = (signature, result)
        except ValueError as error:
            st.error(str(error))
    previous = st.session_state.get("experiment")
    if not previous or previous[0] != signature:
        return
    result = previous[1]
    st.caption(f"{result.train_count:,} training samples · {len(result.holdout_ids):,} holdout samples · "
               f"{len(result.features):,} usable features")
    st.subheader("Held-out performance")
    st.dataframe(result.metrics.style.format({
        "Accuracy": "{:.3f}", "Macro F1": "{:.3f}", "Balanced accuracy": "{:.3f}",
    }), hide_index=True, use_container_width=True)
    method = st.selectbox("Model details", CLASSIFIERS)
    confusion, diagnostics = st.columns(2)
    with confusion:
        st.markdown("**Confusion matrix**")
        st.caption("Rows are observed labels. Columns are predicted labels.")
        matrix = result.confusion(method)
        plot = matrix.rename_axis(index="Observed", columns="Predicted").stack().rename("Count").reset_index()
        st.altair_chart(alt.Chart(plot).mark_rect().encode(
            x="Predicted:N", y="Observed:N",
            color=alt.Color("Count:Q", scale=alt.Scale(scheme="teals")),
            tooltip=["Observed:N", "Predicted:N", "Count:Q"],
        ).properties(height=230), use_container_width=True)
    with diagnostics:
        if method == FUSION:
            st.markdown("**Training loss**")
            history = pd.DataFrame({"Epoch": np.arange(1, len(result.loss) + 1), "Loss": result.loss})
            st.altair_chart(alt.Chart(history).mark_line(color="#128578").encode(
                x="Epoch:Q", y="Loss:Q", tooltip=["Epoch:Q", "Loss:Q"],
            ).properties(height=230), use_container_width=True)
        else:
            label = "Random forest feature importance" if method == FOREST else "Mean absolute coefficient"
            st.markdown(f"**{label}**")
            st.altair_chart(alt.Chart(result.feature_importance(method)).mark_bar(color="#128578").encode(
                x="Importance:Q", y=alt.Y("Feature:N", sort="-x"),
                tooltip=["Feature:N", "Importance:Q"],
            ).properties(height=230), use_container_width=True)

    csv_download("Export holdout predictions", result.holdout(method), "holdout_predictions.csv")
    with st.expander("Score another prepared CSV"):
        st.caption("Upload the same feature columns used for training. The target column is optional for scoring.")
        st.write("Required features: " + ", ".join(result.features))
        uploaded = st.file_uploader("Prediction CSV", type="csv", key="prediction_csv")
        if uploaded:
            try:
                data = pd.read_csv(uploaded)
                missing = set(result.features).difference(data.columns)
                if missing:
                    raise ValueError("Missing feature columns: " + ", ".join(sorted(missing)))
                predictions = result.predict(data, method)
                st.dataframe(predictions, hide_index=True, use_container_width=True)
                st.caption("Model scores are uncalibrated and intended for method evaluation.")
                csv_download("Export new predictions", predictions, "research_predictions.csv")
            except ValueError as error:
                st.error(str(error))


def embeddings_view():
    st.header("Embedding explorer")
    st.write("Project precomputed cell or slide embeddings with PCA and compare vectors by cosine similarity.")
    demo = embeddings.demo_embeddings()
    uploaded = st.file_uploader("Embedding CSV", type="csv",
                                help="Use sample_id, two or more emb_ columns, and an optional group.")
    try:
        frame = embeddings.read_embeddings(uploaded.getvalue()) if uploaded else demo
        points, vectors = embeddings.project(frame)
    except ValueError as error:
        st.error(str(error))
        return
    st.caption(f"{len(frame):,} vectors · {vectors.shape[1]} dimensions · "
               f"{'Uploaded vectors' if uploaded else 'Synthetic vectors'}")
    plotted = points if len(points) <= 4000 else points.sample(4000, random_state=77)
    scatter(plotted, "group")
    if len(plotted) < len(points):
        st.caption(f"PCA plot shows {len(plotted):,} sampled points. Neighbor search uses all vectors.")
    query = st.selectbox("Find neighbors for sample", points.sample_id)
    position = int(points.index[points.sample_id.eq(query)][0])
    try:
        st.dataframe(embeddings.neighbors(points, vectors, position), hide_index=True,
                     use_container_width=True)
    except ValueError as error:
        st.info(str(error))
    csv_download("Download example embedding CSV", demo, "synthetic_embeddings.csv")


def source_card(item):
    with st.container(border=True):
        year = f" · {item.year}" if item.year else ""
        st.caption(f"{item.id} · {item.topic}{year}")
        st.markdown(f"**{item.title}**")
        st.write(item.summary)
        st.markdown(f"[Open source]({item.url})")


def library_view():
    st.header("Evidence library")
    papers, genes = st.tabs(["Research papers", "Genes and variants"])
    with papers:
        entries = evidence.library()
        topics = ["All topics", *sorted({item.topic for item in entries})]
        topic = st.selectbox("Literature topic", topics)
        for item in entries:
            if topic == "All topics" or item.topic == topic:
                source_card(item)
    with genes:
        symbols = sorted({item.title.split()[0] for item in evidence.graph_evidence()})
        gene = st.selectbox("Gene symbol", symbols)
        for item in evidence.gene_edges(gene):
            source_card(item)
