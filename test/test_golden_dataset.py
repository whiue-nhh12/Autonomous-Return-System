"""Regression checks for the chunk-labeled RAG golden dataset."""

from __future__ import annotations

import json
import re
import unittest
from collections import Counter
from pathlib import Path

from evaluation.rag.dataset import load_eval_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "rag" / "golden_dataset.json"
CATALOG_PATH = ROOT / ".agent" / "handoff" / "chunks_catalog.tmp"


class GoldenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.questions = load_eval_dataset(DATASET_PATH)

    def test_dataset_has_unique_sequential_question_ids_and_text(self) -> None:
        questions = self.questions
        ids = [question.question_id for question in questions]
        texts = [question.question for question in questions]

        self.assertGreaterEqual(len(questions), 100)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(texts), len(set(texts)))
        self.assertTrue(all(re.fullmatch(r"Q\d{2,}", question_id) for question_id in ids))
        self.assertEqual(ids[:100], [f"Q{number:02d}" for number in range(1, 101)])

    def test_chunk_labels_match_document_labels_and_have_no_curly_quotes(self) -> None:
        for question in self.questions:
            with self.subTest(question_id=question.question_id):
                self.assertTrue(question.has_chunk_labels)
                self.assertTrue(question.expected_chunks)
                chunk_docs = {chunk.doc for chunk in question.expected_chunks}
                self.assertEqual(chunk_docs, set(question.expected_docs))
                self.assertFalse(question.expected_chunk_ids)
                self.assertNotRegex(question.question, r"[’“”]")
                if question.category is not None:
                    self.assertNotRegex(question.category, r"[’“”]")
                if question.sample_answer is not None:
                    self.assertNotRegex(question.sample_answer, r"[’“”]")

    def test_dataset_covers_documents_and_multi_chunk_retrieval(self) -> None:
        document_counts = Counter(
            doc for question in self.questions for doc in question.expected_docs
        )
        multi_chunk_count = sum(len(question.expected_chunks) >= 2 for question in self.questions)

        self.assertGreaterEqual(multi_chunk_count, 20)
        if CATALOG_PATH.is_file():
            catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
            published_docs = {chunk["source_name"] for chunk in catalog["chunks"]}
            published_refs = {
                (chunk["source_name"], chunk["chunk_index"])
                for chunk in catalog["chunks"]
            }
            self.assertEqual(set(document_counts), published_docs)
            self.assertTrue(all(document_counts[doc] >= 2 for doc in published_docs))
            for question in self.questions:
                for chunk in question.expected_chunks:
                    with self.subTest(question_id=question.question_id, chunk=chunk):
                        self.assertIn((chunk.doc, chunk.chunk_index), published_refs)


if __name__ == "__main__":
    unittest.main()
