# Cancer Genomics Workbench

A local Streamlit project that turns the six-page cancer genomics compendium into a literature and cohort analysis workspace. The bundled cohort has 360 fictional samples and 39 simulated features across RNA expression, copy number, methylation, and mutations. No API key, downloads of model weights, or external dataset are needed for the default demo after installing Python dependencies.

## Run on Windows

From the project folder, use Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501). Press Ctrl+C in the terminal to stop it.

## Workflows

| Page | What you can do |
| --- | --- |
| Research chat | Retrieve cited evidence from the bundled literature and gene knowledge base. Run fixed cohort queries such as `Count samples by cancer type`, `How many samples are in COAD?`, `Compare survival for BRCA vs LUAD`, and `Compare mut_KRAS in COAD vs LUAD`. |
| Cohort explorer | Filter cancer types, inspect missingness and PCA, plot Kaplan–Meier estimates, compare survival with the log-rank test, and compute mutation odds ratios and Fisher’s exact tests. |
| Model lab | Upload any rectangular CSV, choose its target column and optional ID column, then train logistic regression, random forest, and a PyTorch network. Numeric columns are median-imputed and scaled. Text columns are imputed and one-hot encoded. Compare holdout metrics and confusion matrices, explore model diagnostics, and export results or score another CSV. |
| Embeddings | Explore precomputed cell, slide, or other feature embeddings using PCA and cosine nearest neighbors. Download the example CSV to see the format. |
| Evidence library | Browse all 12 references and a compact knowledge base of Reactome gene–pathway links and selected variant identifiers. Sources are linked directly. |

### Generic classification CSV

The Model lab accepts any UTF-8 CSV with a header and at least eight labeled rows. Choose the column you want to predict as the target. The target may be text or numeric. Every other column becomes a feature unless selected as the optional ID column. The app automatically handles missing numeric values, missing text values, unseen text categories, and mixed numeric/text data. The target needs at least two classes with at least two rows per class. Keep the same feature names and measurement units when scoring another CSV.

### Cohort CSV

Use UTF-8 and one row per participant. Provide unique, de-identified `sample_id` values and a `cancer_type` label for each row. Use numeric features prefixed by `rna_`, `cna_`, `meth_`, `mirna_`, `protein_`, `phospho_`, or `mut_`. For mutation columns, encode observed unaltered as 0 and altered as 1. Leave unobserved values blank. Use prepared measurements on consistent scales across cohorts.

Supply both `survival_months` and `event` to enable survival analysis. Time must be nonnegative, with `event=1` for the event of interest and `event=0` for right censoring. Rows with a missing time or event status are excluded from survival calculations.

Download the synthetic cohort from the sidebar for a complete example. All supplied or generated measurements stay in the local Streamlit process. Uploads are limited to 20 MiB. Training requires at least five samples per label and two labels.

For unlabelled scoring, provide `sample_id` and the exact feature columns listed in Model lab, using the training measurement units. Embedding uploads use `sample_id`, at least two numeric `emb_` columns, and an optional `group` label. Use vectors from the same upstream model, checkpoint, and preprocessing pipeline for each upload.

### Optional local LLM synthesis

[Install and start Ollama](https://ollama.com/download) with a downloaded local model. Follow the [Ollama documentation](https://docs.ollama.com/faq) to disable cloud features on the server. Set the model ID before starting Streamlit in the same PowerShell window.

```powershell
ollama list
$env:GENOMICS_OLLAMA_MODEL = "<name from ollama list>"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The chat endpoint is fixed at `127.0.0.1:11434`. A literature request supplies the question and retrieved source summaries. Cohort tables and prediction inputs are processed by Python. The app checks that claim citation IDs refer to the retrieved sources. Researchers should verify the synthesis against the linked sources. If synthesis is unavailable, chat displays the local search results.

## Methods and scope

- Retrieval uses TF–IDF relevance, a topic filter, and exact gene and variant matches. The library contains original short summaries and direct source links.
- Model evaluation uses one fixed 75/25 stratified split. Feature filtering, median imputation, and scaling are fitted on training rows. Metrics describe only the active dataset’s holdout. Model scores are uncalibrated.
- Survival and mutation comparisons are exploratory, unadjusted, and uncorrected for multiple testing. The synthetic cohort contains intentionally simulated class signal and follow-up times.
- The named foundation models are literature references. The app can explore compatible exported embeddings. To run those checkpoints, use the original projects with their required inputs and hardware.
- The workbench is for research and education. Clinical validation and patient-specific interpretation are outside its scope.

## Source files

```text
app.py                   Streamlit entry point and research chat
genomics/cohort.py        CSV handling, demo cohort, and statistics
genomics/models.py        scikit-learn baselines and PyTorch training
genomics/evidence.py      Local search, gene knowledge base, and Ollama
genomics/embeddings.py    Embedding validation, PCA, and nearest neighbors
genomics/ui.py            Research views and visualizations
data/literature.json      Twelve cited compendium summaries
tests/test_project.py     Backend tests and Streamlit smoke tests
requirements.txt         Python dependencies
.streamlit/config.toml    Local binding, upload size, and theme
```

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
