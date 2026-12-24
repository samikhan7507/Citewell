# Evaluation test sets

## Answerable questions: `starter_*.json` (24 questions)

Written from the four sample documents so the test suite and evaluation runner work out of the box:
a lease (7), a loan (5), a 10-K excerpt for "Sample Corp" (6) and financial statements for "Beacon Industries" (6).
Questions name the company where both reports contain the same metric, so each has one defensible answer.

Each item needs: `id`, `question`, `expected_answer`, `expected_source_doc`, `expected_clause_number` (or `null` for
documents without numbered clauses) and `expected_keywords` (single words or numbers are safest, since PDF line
wrapping can split phrases). Item ids must be unique across all files.

To use your own hand-labelled set, add your JSON files here and delete the `starter_*.json` files.

## Unanswerable questions: `unanswerable/` (13 questions)

Questions about topics that appear in **none** of the sample documents (a phone number, an auditor, dividends, ...),
plus one off-topic question. They measure whether CiteWell declines instead of inventing an answer. Each item needs
`id` and `question`; `note` is optional. These files are deliberately kept out of the answerable set, so retrieval
metrics are never computed for them. If you replace the sample documents, rewrite this set too: a question is only
"unanswerable" while its topic really is absent.
