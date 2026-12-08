"""Regression tests for the data, statistics, models and Streamlit entry point."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from genomics import cohort, embeddings, evidence, models

ROOT = Path(__file__).resolve().parents[1]


class CohortTests(unittest.TestCase):
    def test_csv_preserves_id_and_rejects_bad_input(self):
        frame = cohort.read_cohort(b"sample_id,cancer_type,rna_X,mut_X\n001,A,,1\n002,B,2,0\n")
        self.assertEqual(frame.sample_id.tolist(), ["001", "002"])
        self.assertTrue(pd.isna(frame.loc[0, "rna_X"]))
        cases = [
            b"sample_id,cancer_type,rna_X\nx,A,not a number\n",
            b"sample_id,cancer_type,rna_X\nx,A,1,extra\n",
            b"sample_id,cancer_type\nx,A\nx,B\n",
            b"sample_id,cancer_type,survival_months,event\nx,A,-1,1\n",
            b"sample_id,cancer_type,survival_months,event\nx,A,1,2\n",
            b"sample_id,cancer_type,mut_X\nx,A,0.1\n",
        ]
        for content in cases:
            with self.subTest(content=content), self.assertRaises(ValueError):
                cohort.read_cohort(content)

    def test_survival_handles_censoring_and_ties(self):
        first = pd.DataFrame({"survival_months": [1, 1, 2, 3], "event": [1, 0, 1, 0]})
        second = pd.DataFrame({"survival_months": [2, 4, 5], "event": [0, 1, 0]})
        result = cohort.kaplan_meier(first)
        np.testing.assert_allclose(result.Survival, [1, 0.75, 0.375, 0.375])
        self.assertEqual(result["At risk"].tolist(), [4, 4, 2, 1])
        self.assertAlmostEqual(cohort.log_rank(first, second), cohort.log_rank(second, first))
        with self.assertRaises(ValueError):
            cohort.log_rank(first.assign(event=0), second.assign(event=0))

    def test_cohort_chat_resolves_whole_labels_and_mutation_table(self):
        data = cohort.demo_cohort()
        self.assertEqual(cohort.cohort_question("How many samples are in COAD?", data)[0],
                         "COAD: 120 samples.")
        self.assertIn("p =", cohort.cohort_question("Compare survival for BRCA vs LUAD", data)[0])
        _, table = cohort.cohort_question("Compare mut_KRAS in COAD vs LUAD", data)
        self.assertEqual(table.sum(axis=1).tolist(), [120, 120])
        self.assertIsNone(cohort.cohort_question("Explain Geneformer", data))


class EvidenceTests(unittest.TestCase):
    def test_retrieval_filters_and_abstains(self):
        self.assertEqual(len(evidence.library()), 12)
        self.assertEqual(evidence.retrieve("How does scGPT learn single-cell embeddings?")[0].id, "P01")
        self.assertEqual(evidence.retrieve("What is BRAF V600E?")[0].id, "V02")
        self.assertEqual(evidence.retrieve("Who won the chess championship?"), ())
        self.assertEqual(evidence.retrieve("scGPT", "Pathology"), ())
        self.assertEqual({item.id for item in evidence.gene_edges("EGFR")}, {"G02", "V03"})

    @patch("genomics.evidence.HTTPConnection")
    def test_local_claims_require_retrieved_source_ids(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        selected = evidence.retrieve("scGPT")
        response.read.return_value = (
            b'{"message":{"content":"{\\"claims\\":[{\\"text\\":\\"example\\",\\"source_id\\":\\"P01\\"}]}"}}'
        )
        self.assertEqual(evidence.synthesize("scGPT", selected, "local"), (("example", "P01"),))
        response.read.return_value = response.read.return_value.replace(b"P01", b"P99")
        self.assertIsNone(evidence.synthesize("scGPT", selected, "local"))


class ModelTests(unittest.TestCase):
    def test_holdout_and_inference_for_all_estimators(self):
        frame = cohort.demo_cohort(90)
        experiment = models.train(frame, cohort.feature_columns(frame), epochs=2)
        self.assertEqual(set(experiment.estimators), set(models.CLASSIFIERS))
        self.assertEqual(len(experiment.loss), 2)
        self.assertEqual(experiment.train_count + len(experiment.holdout_ids), len(frame))
        for name in models.CLASSIFIERS:
            held = experiment.holdout(name)
            self.assertEqual(len(held), 23)
            self.assertEqual(experiment.confusion(name).to_numpy().sum(), len(held))
            new = experiment.predict(frame.head(3), name)
            np.testing.assert_allclose(new.filter(like="score_").sum(axis=1), 1, atol=1e-6)

    def test_embedding_validation_and_neighbors(self):
        raw = b"sample_id,emb_1,emb_2,group\nA,1,0,one\nB,0.9,0.1,one\nC,0,1,two\n"
        frame = embeddings.read_embeddings(raw)
        points, values = embeddings.project(frame)
        self.assertEqual(embeddings.neighbors(points, values, 0).sample_id.tolist(), ["B", "C"])
        with self.assertRaises(ValueError):
            embeddings.read_embeddings(raw.replace(b"0.9,0.1", b"0.9,"))


class StreamlitTests(unittest.TestCase):
    @patch.dict(os.environ, {"GENOMICS_OLLAMA_MODEL": ""})
    def test_pages_and_model_button(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("scGPT" in item.value for item in app.markdown))
        for page in ["Cohort explorer", "Embeddings", "Evidence library", "Model lab"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
        app.slider[0].set_value(4)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(item.value == "Held-out performance" for item in app.subheader))


if __name__ == "__main__":
    unittest.main()
