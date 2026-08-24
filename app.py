from pathlib import Path

import open_clip
import pandas as pd
import streamlit as st
import torch
from PIL import Image


st.set_page_config(
	page_title="FairLens | FACET Vision Audit",
	page_icon="🔎",
	layout="wide",
)

TARGET_CLASSES = [
	"nurse",
	"basketball_player",
	"soccer_player",
	"dancer",
	"guitarist",
	"singer",
	"farmer",
	"soldier",
]


@st.cache_resource
def load_model():
	model, _, preprocess = open_clip.create_model_and_transforms(
		"ViT-B-32", pretrained="openai"
	)
	tokenizer = open_clip.get_tokenizer("ViT-B-32")
	model.eval()
	return model, preprocess, tokenizer


@st.cache_data
def prepare_text_features(_model, _tokenizer):
	prompts = [f"a photo of a {name.replace('_', ' ')}" for name in TARGET_CLASSES]
	tokens = _tokenizer(prompts)
	with torch.inference_mode():
		features = _model.encode_text(tokens)
		features /= features.norm(dim=-1, keepdim=True)
	return features


def predict(image, model, preprocess, text_features):
	image_input = preprocess(image).unsqueeze(0)
	with torch.inference_mode():
		image_features = model.encode_image(image_input)
		image_features /= image_features.norm(dim=-1, keepdim=True)
		probabilities = (100 * image_features @ text_features.T).softmax(dim=-1)
	return sorted(
		zip(TARGET_CLASSES, probabilities.cpu().numpy()[0]),
		key=lambda result: result[1],
		reverse=True,
	)


def display_name(value):
	return value.replace("_", " ").title()


def load_csv(filename):
	path = Path(__file__).parent / filename
	return pd.read_csv(path)


st.markdown(
	"""
	<style>
	.block-container { max-width: 1180px; padding-top: 2rem; }
	.hero { padding: 1.2rem 0 0.6rem; }
	.hero h1 { margin-bottom: 0.2rem; color: #17324d; }
	.hero p { color: #557087; font-size: 1.05rem; }
	</style>
	""",
	unsafe_allow_html=True,
)

st.markdown(
	"""
	<div class="hero">
	  <h1>FairLens</h1>
	  <p>Explore what a vision model predicts, then inspect how its accuracy changes across groups.</p>
	</div>
	""",
	unsafe_allow_html=True,
)

tab_prediction, tab_audit = st.tabs(["Live prediction", "Fairness audit"])

with tab_prediction:
	st.subheader("Try a photo")
	st.caption(
		"Upload a person photo and compare it with eight activity or role categories. "
		"The model does not infer gender or skin tone from the uploaded image."
	)
	uploaded_file = st.file_uploader(
		"Choose an image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
	)

	if uploaded_file is None:
		st.info("Upload a JPG or PNG image to see the model's ranked predictions.")
	else:
		image = Image.open(uploaded_file).convert("RGB")
		image_column, result_column = st.columns([1, 1], gap="large")

		with image_column:
			st.image(image, caption=uploaded_file.name, use_container_width=True)

		with st.spinner("Loading the model and analyzing the image..."):
			model, preprocess, tokenizer = load_model()
			text_features = prepare_text_features(model, tokenizer)
			predictions = predict(image, model, preprocess, text_features)

		with result_column:
			top_class, top_probability = predictions[0]
			st.metric("Top prediction", display_name(top_class), f"{top_probability * 100:.1f}%")
			st.write("**Ranked predictions**")
			for class_name, probability in predictions:
				st.write(f"{display_name(class_name)} · {probability * 100:.1f}%")
				st.progress(float(probability))

with tab_audit:
	st.subheader("FACET benchmark results")
	st.caption(
		"These results are a benchmark audit of the model. Gender presentation and skin tone "
		"are evaluation groups, not predictions for a new image."
	)

	try:
		results = load_csv("results.csv")
		findings = load_csv("fairness_findings.csv")
		metric_one, metric_two, metric_three = st.columns(3)
		metric_one.metric("Images evaluated", f"{len(results):,}")
		metric_two.metric("Overall accuracy", f"{results['correct'].mean() * 100:.1f}%")
		metric_three.metric("Classes audited", results["true_class"].nunique())

		st.write("**Key findings**")
		st.dataframe(
			findings.rename(
				columns={
					"class": "Class",
					"attribute": "Group attribute",
					"acc_a": "Group A accuracy",
					"acc_b": "Group B accuracy",
					"gap": "Accuracy gap",
					"p_value": "p-value",
					"significant": "Significant",
				}
			),
			use_container_width=True,
			hide_index=True,
		)

		st.write("**Accuracy by class**")
		class_accuracy = (
			results.groupby("true_class")["correct"].mean().sort_values(ascending=False) * 100
		)
		st.bar_chart(class_accuracy.rename("Accuracy (%)"))
		st.image(
			Path(__file__).parent / "fairness_heatmaps.png",
			caption="Accuracy across gender-presentation and skin-tone groups",
			use_container_width=True,
		)
	except FileNotFoundError:
		st.error("The audit CSV files are missing. Run the notebook export cells first.")