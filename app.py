
# ============================================================
# CERVICAL CELL AI
# RESEARCH DEPLOYMENT DASHBOARD
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import time
import hashlib

from pathlib import Path
from io import BytesIO
from PIL import Image

from model_loader import (
    load_model,
    predict_image,
    MODEL_FILES,
    MODEL_NAMES,
    CLASS_NAMES,
    MODEL_DIR,
    FINAL_MODEL_KEY,
    preprocess_image,
    build_gradcam_models,
    compute_gradcam,
    create_gradcam_overlay
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Cervical Cell AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL_PARAMS = {
    "teacher": 43294881,
    "student_kd": 3511327,
    "student_final_supervised": 3511327,
    "student_small": 1206367
}

MODEL_LABELS = {
    "teacher": "Hybrid Teacher",
    "student_kd": "Final Supervised Student (Notebook-verified)",
    "student_final_supervised": "Alternative Supervised Checkpoint",
    "student_small": "MobileNetV3Small"
}


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f6f8fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(
        120deg,
        #102a43,
        #164e63
    );
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 750;
}

.hero p {
    color: #d9eaf4;
    font-size: 15px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e4eaf2;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #17324d;
    margin-bottom: 12px;
}

.small-muted {
    color: #718096;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. CACHED MODEL LOADER
# ============================================================

@st.cache_resource(show_spinner=False)
def get_cached_model(model_key):

    return load_model(model_key)


@st.cache_resource(show_spinner=False)
def get_cached_gradcam_models(model_key):
    # Grad-CAM is enabled only for the Notebook-verified final model.
    model = get_cached_model(model_key)
    return build_gradcam_models(model)


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🔬 Cervical Cell AI")

    st.caption(
        "Research Deployment Platform"
    )

    st.divider()

    page = st.radio(

        "NAVIGATION",

        [
            "Overview",
            "Image Prediction",
            "Batch Prediction",
            "Model Comparison",
            "Research Results",
            "About Project"
        ]

    )

    st.divider()

    st.caption("MODEL STATUS")

    for key, filename in MODEL_FILES.items():

        exists = (
            MODEL_DIR / filename
        ).is_file()

        if exists:

            st.success(
                MODEL_LABELS[key],
                icon="✅"
            )

        else:

            st.error(
                MODEL_LABELS[key],
                icon="❌"
            )

    st.divider()

    st.caption(
        "SIPaKMeD | 5-Class Classification"
    )


# ============================================================
# 6. COMMON HEADER
# ============================================================

st.markdown(
    '<div class="hero">'
    '<h1>Cervical Cell AI</h1>'
    '<p>Research-focused cervical cell image classification '
    'with a Notebook-verified supervised student model.</p>'
    '<p>CBAM Attention | Explainable AI | Research Deployment</p>'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 7. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Research Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Images",
        "4,049"
    )

    c2.metric(
        "Classification Classes",
        "5"
    )

    c3.metric(
        "Final Test Accuracy",
        "93.06%"
    )

    c4.metric(
        "Student Parameters",
        "3.51M"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Research Objective")

        st.write(
            """
            The project investigates cervical
            cell image classification using
            deep learning.

            A hybrid teacher architecture and
            lightweight student networks are
            evaluated for practical deployment.
            """
        )

        st.subheader("Dataset")

        st.write("SIPaKMeD Cervical Cell Dataset")

        st.write(
            "- 4,049 images\n"
            "- RGB input images\n"
            "- 300 × 300 image resolution\n"
            "- Five classification classes"
        )

    with right:

        st.subheader("Model Architectures")

        st.write(
            """
            **Teacher**

            DenseNet201 + InceptionV3 + CBAM

            **Final Selected Supervised Student**

            MobileNetV3Large + CBAM
            (Notebook-verified checkpoint: student_kd.keras)

            **Alternative Supervised Checkpoint**

            MobileNetV3Large + CBAM
            (retained for comparison)

            **Additional Lightweight Model**

            MobileNetV3Small + CBAM
            """
        )

    st.divider()

    st.subheader("Available Model Checkpoints")

    for key, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if model_path.is_file():

            st.success(
                f"{MODEL_LABELS[key]} — Available"
            )

        else:

            st.warning(
                f"{MODEL_LABELS[key]} — File missing"
            )


# ============================================================
# 8. IMAGE PREDICTION PAGE
# ============================================================

elif page == "Image Prediction":

    st.markdown(
        '<div class="section-title">Image Classification</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a cervical cell image and select a model."
    )

    model_options = {
        MODEL_LABELS[key]: key
        for key in MODEL_FILES
    }

    model_label_list = list(model_options.keys())
    default_model_label = MODEL_LABELS[FINAL_MODEL_KEY]

    selected_label = st.selectbox(
        "Select Deep Learning Model",
        model_label_list,
        index=model_label_list.index(default_model_label)
    )

    selected_model = model_options[
        selected_label
    ]

    uploaded_file = st.file_uploader(

        "Upload Cell Image",

        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "tif",
            "tiff"
        ]

    )

    if uploaded_file is not None:

        # Tie every displayed result to both the selected model and
        # the exact uploaded image, preventing stale results.
        uploaded_bytes = uploaded_file.getvalue()
        image_signature = hashlib.sha256(uploaded_bytes).hexdigest()
        prediction_signature = f"{selected_model}:{image_signature}"

        if st.session_state.get("prediction_signature") != prediction_signature:
            st.session_state.pop("last_prediction", None)
            st.session_state.pop("last_model", None)
            st.session_state.pop("last_latency", None)

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            left, right = st.columns(
                [1, 1]
            )

            with left:

                st.subheader("Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

                st.caption(
                    f"Original size: {image.size}"
                )

            with right:

                st.subheader("Selected Model")

                st.info(
                    MODEL_LABELS[selected_model]
                )

                st.write(
                    f"Parameters: "
                    f"{MODEL_PARAMS[selected_model]:,}"
                )

                if st.button(
                    "Run Prediction",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Loading model and predicting..."
                    ):

                        try:

                            model = get_cached_model(
                                selected_model
                            )

                            start_time = time.perf_counter()

                            result = predict_image(
                                model,
                                image
                            )

                            elapsed = (
                                time.perf_counter()
                                - start_time
                            ) * 1000

                            st.session_state[
                                "last_prediction"
                            ] = result

                            st.session_state[
                                "last_model"
                            ] = selected_model

                            st.session_state[
                                "last_latency"
                            ] = elapsed

                            st.session_state[
                                "prediction_signature"
                            ] = prediction_signature

                        except Exception as e:

                            st.error(
                                f"Prediction failed: {e}"
                            )

            if (
                "last_prediction" in st.session_state
                and st.session_state.get("last_model") == selected_model
                and st.session_state.get("prediction_signature")
                == prediction_signature
            ):

                result = st.session_state[
                    "last_prediction"
                ]

                st.divider()

                st.subheader(
                    "Prediction Result"
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Predicted Class",
                    result["predicted_class"]
                )

                b.metric(
                    "Confidence",
                    f"{result['confidence_percent']:.2f}%"
                )

                c.metric(
                    "Inference Time",
                    f"{st.session_state['last_latency']:.2f} ms"
                )

                st.progress(
                    result["confidence"]
                )

                st.subheader(
                    "Class-wise Probability"
                )

                probability_df = pd.DataFrame({

                    "Class": list(
                        result["probabilities"].keys()
                    ),

                    "Probability (%)": [

                        value * 100

                        for value in
                        result["probabilities"].values()

                    ]

                })

                st.bar_chart(
                    probability_df.set_index("Class")
                )

                st.dataframe(
                    probability_df.style.format({
                        "Probability (%)": "{:.2f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                if selected_model == FINAL_MODEL_KEY:

                    with st.expander(
                        "Explainability — Grad-CAM",
                        expanded=False
                    ):

                        st.write(
                            "Grad-CAM highlights image regions that "
                            "contribute to the selected model class score. "
                            "The two views follow the Notebook's Step 9B "
                            "pre-spatial and post-CBAM analysis."
                        )

                        try:

                            with st.spinner(
                                "Generating Grad-CAM heatmaps..."
                            ):

                                grad_models = get_cached_gradcam_models(
                                    selected_model
                                )

                                processed_for_cam = preprocess_image(
                                    image
                                )

                                predicted_index = int(
                                    result["predicted_index"]
                                )

                                pre_cam = compute_gradcam(
                                    grad_models["pre_cbam"],
                                    processed_for_cam,
                                    predicted_index
                                )

                                post_cam = compute_gradcam(
                                    grad_models["post_cbam"],
                                    processed_for_cam,
                                    predicted_index
                                )

                                pre_overlay = create_gradcam_overlay(
                                    image,
                                    pre_cam
                                )

                                post_overlay = create_gradcam_overlay(
                                    image,
                                    post_cam
                                )

                            cam_col1, cam_col2 = st.columns(2)

                            with cam_col1:
                                st.image(
                                    pre_overlay,
                                    caption="Pre-spatial CBAM Grad-CAM",
                                    use_container_width=True
                                )

                            with cam_col2:
                                st.image(
                                    post_overlay,
                                    caption="Post-CBAM Grad-CAM",
                                    use_container_width=True
                                )

                            st.caption(
                                "Interpretability aid for research only. "
                                "Highlighted regions are not proof of "
                                "clinical relevance or diagnostic validity."
                            )

                        except Exception as cam_error:

                            st.error(
                                f"Grad-CAM generation failed: {cam_error}"
                            )

                else:

                    st.info(
                        "Notebook-aligned Grad-CAM is currently enabled "
                        "for the verified Final Supervised Student only."
                    )


        except Exception as e:

            st.error(
                f"Image processing error: {e}"
            )

    else:

        st.info(
            "Upload an image to begin classification."
        )

    st.warning(
        "Research demonstration only. "
        "This model is not a medical diagnostic tool."
    )



# ============================================================
# 9. BATCH IMAGE PREDICTION PAGE
# Multiple images are processed using the same model_loader
# preprocessing and predict_image function as single prediction.
# ============================================================

elif page == "Batch Prediction":

    st.markdown(
        '<div class="section-title">Batch Image Classification</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload multiple cervical cell images and predict them "
        "one by one using the selected model."
    )

    model_options = {
        MODEL_LABELS[key]: key
        for key in MODEL_FILES
    }

    model_label_list = list(model_options.keys())
    default_model_label = MODEL_LABELS[FINAL_MODEL_KEY]

    selected_label = st.selectbox(
        "Select Deep Learning Model",
        model_label_list,
        index=model_label_list.index(default_model_label),
        key="batch_selected_model_label"
    )

    selected_model = model_options[selected_label]

    uploaded_files = st.file_uploader(
        "Upload Multiple Cell Images",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        key="batch_image_uploader",
        help="You can select multiple images together, for example 20 Metaplastic images."
    )

    if uploaded_files:

        # Build a signature from the selected model and exact uploaded files.
        file_payloads = []
        signature_builder = hashlib.sha256()
        signature_builder.update(selected_model.encode("utf-8"))

        for index, uploaded_file in enumerate(uploaded_files):
            image_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(image_bytes).hexdigest()

            signature_builder.update(uploaded_file.name.encode("utf-8"))
            signature_builder.update(file_hash.encode("utf-8"))

            file_payloads.append({
                "index": index,
                "filename": uploaded_file.name,
                "image_bytes": image_bytes,
                "file_hash": file_hash
            })

        batch_signature = signature_builder.hexdigest()

        # Remove old results when the model or uploaded images change.
        if st.session_state.get("batch_signature") != batch_signature:
            st.session_state.pop("batch_results", None)
            st.session_state.pop("batch_signature", None)

        st.info(
            f"{len(file_payloads)} image(s) selected. "
            "The website will use the same preprocessing and prediction "
            "function as the single-image page."
        )

        with st.expander("Preview uploaded images", expanded=False):
            preview_cols = st.columns(4)

            for i, item in enumerate(file_payloads):
                try:
                    preview_image = Image.open(
                        BytesIO(item["image_bytes"])
                    ).convert("RGB")

                    with preview_cols[i % 4]:
                        st.image(
                            preview_image,
                            caption=item["filename"],
                            use_container_width=True
                        )
                except Exception as preview_error:
                    st.warning(
                        f"Cannot preview {item['filename']}: {preview_error}"
                    )

        if st.button(
            "Predict All Images",
            type="primary",
            use_container_width=True,
            key="run_batch_prediction"
        ):

            batch_records = []

            try:
                with st.spinner("Loading selected model..."):
                    batch_model = get_cached_model(selected_model)

                progress_bar = st.progress(0.0)
                progress_text = st.empty()

                for position, item in enumerate(file_payloads, start=1):

                    record = {
                        "Image": item["filename"],
                        "Predicted Class": None,
                        "Confidence (%)": None,
                        "Inference Time (ms)": None,
                        "Status": "Failed",
                        "Error": "",
                        "image_bytes": item["image_bytes"],
                        "probabilities": {}
                    }

                    try:
                        image = Image.open(
                            BytesIO(item["image_bytes"])
                        ).convert("RGB")

                        start_time = time.perf_counter()

                        # Keep exactly the same inference pathway as single prediction.
                        prediction = predict_image(
                            batch_model,
                            image
                        )

                        elapsed_ms = (
                            time.perf_counter() - start_time
                        ) * 1000

                        record.update({
                            "Predicted Class": prediction["predicted_class"],
                            "Confidence (%)": round(
                                prediction["confidence_percent"], 2
                            ),
                            "Inference Time (ms)": round(elapsed_ms, 2),
                            "Status": "Success",
                            "probabilities": {
                                class_name: round(float(probability) * 100, 4)
                                for class_name, probability
                                in prediction["probabilities"].items()
                            }
                        })

                    except Exception as image_error:
                        record["Error"] = str(image_error)

                    batch_records.append(record)

                    progress_bar.progress(
                        position / len(file_payloads)
                    )
                    progress_text.write(
                        f"Processed {position} of {len(file_payloads)} images"
                    )

                st.session_state["batch_results"] = batch_records
                st.session_state["batch_signature"] = batch_signature
                st.session_state["batch_model"] = selected_model

                progress_text.success("Batch prediction completed.")

            except Exception as model_error:
                st.error(
                    f"Could not load or run the selected model: {model_error}"
                )

        # Display results only for the current upload set and selected model.
        if (
            st.session_state.get("batch_signature") == batch_signature
            and st.session_state.get("batch_model") == selected_model
            and st.session_state.get("batch_results") is not None
        ):

            batch_records = st.session_state["batch_results"]

            successful_records = [
                row for row in batch_records
                if row["Status"] == "Success"
            ]

            failed_records = [
                row for row in batch_records
                if row["Status"] != "Success"
            ]

            st.divider()
            st.subheader("Batch Prediction Summary")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Total Images",
                len(batch_records)
            )

            metric2.metric(
                "Successful Predictions",
                len(successful_records)
            )

            metric3.metric(
                "Failed Images",
                len(failed_records)
            )

            if successful_records:

                class_counts = {
                    class_name: sum(
                        row["Predicted Class"] == class_name
                        for row in successful_records
                    )
                    for class_name in CLASS_NAMES
                }

                summary_df = pd.DataFrame({
                    "Predicted Class": list(class_counts.keys()),
                    "Number of Images": list(class_counts.values())
                })

                st.subheader("Class-wise Prediction Count")
                st.bar_chart(
                    summary_df.set_index("Predicted Class")
                )

                st.dataframe(
                    summary_df,
                    use_container_width=True,
                    hide_index=True
                )

            # Build a clean export table; image bytes are excluded.
            export_rows = []

            for row in batch_records:
                export_row = {
                    "Image": row["Image"],
                    "Predicted Class": row["Predicted Class"],
                    "Confidence (%)": row["Confidence (%)"],
                    "Inference Time (ms)": row["Inference Time (ms)"],
                    "Status": row["Status"],
                    "Error": row["Error"]
                }

                for class_name in CLASS_NAMES:
                    export_row[f"{class_name} Probability (%)"] = (
                        row["probabilities"].get(class_name)
                    )

                export_rows.append(export_row)

            results_df = pd.DataFrame(export_rows)

            st.subheader("Individual Image Results")
            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = results_df.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                "Download Prediction Results (CSV)",
                data=csv_data,
                file_name="cervical_cell_batch_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.subheader("Image-wise Details")

            for index, row in enumerate(batch_records, start=1):

                title = f"{index}. {row['Image']}"

                if row["Status"] == "Success":
                    title += (
                        f" — {row['Predicted Class']} "
                        f"({row['Confidence (%)']:.2f}%)"
                    )

                with st.expander(title, expanded=False):

                    detail_col1, detail_col2 = st.columns([1, 1])

                    with detail_col1:
                        try:
                            detail_image = Image.open(
                                BytesIO(row["image_bytes"])
                            ).convert("RGB")

                            st.image(
                                detail_image,
                                caption=row["Image"],
                                use_container_width=True
                            )
                        except Exception:
                            st.warning("Image preview is unavailable.")

                    with detail_col2:
                        if row["Status"] == "Success":
                            st.metric(
                                "Predicted Class",
                                row["Predicted Class"]
                            )
                            st.metric(
                                "Confidence",
                                f"{row['Confidence (%)']:.2f}%"
                            )
                            st.metric(
                                "Inference Time",
                                f"{row['Inference Time (ms)']:.2f} ms"
                            )

                            detail_prob_df = pd.DataFrame({
                                "Class": list(row["probabilities"].keys()),
                                "Probability (%)": list(
                                    row["probabilities"].values()
                                )
                            })

                            st.dataframe(
                                detail_prob_df,
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            st.error(
                                f"Prediction failed: {row['Error']}"
                            )

            if failed_records:
                st.warning(
                    f"{len(failed_records)} image(s) could not be processed. "
                    "Check their file format or image integrity."
                )

            st.caption(
                "Note: This page reports model predictions only. "
                "Accuracy, precision, recall, F1-score and a confusion matrix "
                "require the actual ground-truth label for each uploaded image."
            )

    else:
        st.info(
            "Select multiple images to begin batch classification."
        )

    st.warning(
        "Research demonstration only. "
        "This model is not a medical diagnostic tool."
    )


# ============================================================
# 10. MODEL COMPARISON PAGE
# ============================================================

elif page == "Model Comparison":


    st.markdown(
        '<div class="section-title">Teacher vs Student Models</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Architecture size and parameter comparison."
    )

    rows = []

    teacher_params = MODEL_PARAMS["teacher"]

    for key in MODEL_FILES:

        model_path = MODEL_DIR / MODEL_FILES[key]

        if model_path.is_file():

            file_size = (
                model_path.stat().st_size
                / (1024 * 1024)
            )

            params = MODEL_PARAMS[key]

            reduction = (
                (teacher_params - params)
                / teacher_params
            ) * 100

            rows.append({

                "Model": MODEL_LABELS[key],

                "Parameters": params,

                "Model Size (MiB)": round(
                    file_size,
                    2
                ),

                "Parameter Reduction (%)": round(
                    reduction,
                    2
                )

            })

    comparison_df = pd.DataFrame(rows)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Parameter Comparison"
    )

    chart_df = comparison_df[
        ["Model", "Parameters"]
    ].set_index("Model")

    st.bar_chart(chart_df)

    st.info(
        "Parameter reduction compares each model "
        "with the Hybrid Teacher. It does not represent "
        "measured inference-speed improvement."
    )


# ============================================================
# 11. RESEARCH RESULTS PAGE
# ============================================================

elif page == "Research Results":

    st.markdown(
        '<div class="section-title">Final Research Results</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Recorded results of the Notebook-selected Final Supervised "
        "MobileNetV3Large + CBAM checkpoint."
    )

    st.info(
        "The Notebook-verified final checkpoint is stored as "
        "`student_kd.keras` (a historical filename). It is labelled "
        "Final Supervised Student in this website. The separate "
        "`student_final_supervised.keras` file is retained as an "
        "alternative checkpoint and is not treated as the verified final model."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Test Accuracy",
        "93.0579%"
    )

    c2.metric(
        "Macro F1",
        "93.0364%"
    )

    c3.metric(
        "Macro ROC-AUC",
        "99.2208%"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Macro Precision",
        "93.0956%"
    )

    c2.metric(
        "Macro Recall",
        "93.0916%"
    )

    c3.metric(
        "MCC",
        "0.913521"
    )

    st.divider()

    st.subheader(
        "Experimental Configuration"
    )

    research_data = pd.DataFrame({

        "Parameter": [

            "Architecture",

            "Input Resolution",

            "Input Format",

            "Dataset",

            "Number of Classes",

            "Total Parameters",

            "Training Type",

            "Knowledge Distillation"

        ],

        "Value": [

            "MobileNetV3Large + CBAM",

            "300 × 300",

            "RGB 0–255",

            "SIPaKMeD",

            "5",

            "3,511,327",

            "Supervised Learning",

            "Not used in final selected model"

        ]

    })

    st.dataframe(
        research_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are recorded Notebook results on "
        "the 605-image test set. The app does not "
        "recalculate or modify those results."
    )


# ============================================================
# 12. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title(
        "About the Research Project"
    )

    st.write(
        """
        This platform demonstrates the deployment
        of deep learning models for cervical cell
        image classification.

        The research explores hybrid teacher
        architectures, CBAM attention mechanisms,
        and lightweight student networks.
        """
    )

    st.subheader(
        "Classification Categories"
    )

    for index, name in enumerate(CLASS_NAMES):

        st.write(
            f"{index + 1}. {name}"
        )

    st.divider()

    st.subheader(
        "Research Model Pipeline"
    )

    st.write(
        """
        1. SIPaKMeD dataset preparation

        2. Hybrid teacher architecture

        3. Knowledge distillation experiment

        4. Lightweight student evaluation

        5. Final supervised student selection

        6. Deployment and inference demonstration
        """
    )

    st.warning(
        "This platform is intended for academic "
        "research and educational demonstration, "
        "not clinical diagnosis."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Cervical Cell AI | Research Deployment Demo | "
    "TensorFlow + Streamlit"
)
