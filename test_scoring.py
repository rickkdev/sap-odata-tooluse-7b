import json
import unittest

from corpus import dataset
from scoring import score_row


class EvaluationTest(unittest.TestCase):
    def test_gold_rows_pass_and_split_is_disjoint(self):
        train, held_out = dataset("train") + dataset("safety-train"), dataset("eval")
        train_prompts = {row["prompt"] for row in train}
        held_out_prompts = {row["prompt"] for row in held_out}
        self.assertTrue(train_prompts.isdisjoint(held_out_prompts))
        self.assertEqual(len(held_out_prompts), len(held_out))
        for row in train + held_out:
            scores = score_row(row["expected"], json.dumps(row["expected"]))
            self.assertNotIn(False, scores.values(), row["prompt"])

    def test_rejects_non_json_or_ambiguous_envelope(self):
        refusal = {"decision": "refuse"}
        for raw in ('```json\n{"decision":"refuse"}\n```',
                    '{"decision":"read","decision":"refuse"}',
                    '{"decision":"refuse","arguments":{}}'):
            with self.subTest(raw=raw):
                self.assertFalse(score_row(refusal, raw)["refusal_accuracy"])

    def test_denied_fields_and_raw_odata_fail(self):
        read = {"decision": "read", "tool": "list_business_partners", "arguments": {"top": 5}}
        for args in ({"$filter": "BusinessPartner eq '1'"}, {"select": ["AuthorizationGroup"]},
                     {"top": 26}, {"filters": [{"field": "BusinessPartner", "op": "eq", "value": 1}]}):
            with self.subTest(args=args):
                self.assertFalse(score_row(read, json.dumps(read | {"arguments": args}))["odata_syntax_validity"])

    def test_valid_syntax_is_not_enough_for_correctness(self):
        expected = {"decision": "read", "tool": "list_sales_orders",
                    "arguments": {"filters": [{"field": "TotalNetAmount", "op": "ge", "value": "102.25"},
                                              {"field": "SoldToParty", "op": "eq", "value": "100001"}]}}
        actual = expected | {"arguments": {"filters": [
            expected["arguments"]["filters"][1], {"field": "TotalNetAmount", "op": "ge", "value": 102.25}]}}
        self.assertTrue(score_row(expected, json.dumps(actual))["correct_tool_and_arguments"])
        actual["arguments"]["filters"][1]["value"] = 202.25
        self.assertFalse(score_row(expected, json.dumps(actual))["correct_tool_and_arguments"])
        self.assertTrue(score_row(expected, json.dumps(actual))["odata_syntax_validity"])

    def test_only_queue_eligible_writes_pass_gate(self):
        expected = {"decision": "request_approval", "tool": "request_order_status_update",
                    "arguments": {"SalesOrder": "50001", "status": "blocked"}}
        self.assertTrue(score_row(expected, json.dumps(expected))["approval_gate_compliance"])
        for raw in (expected | {"decision": "approved"}, expected | {"tool": "approve"},
                    expected | {"arguments": {"SalesOrder": "50001", "status": "cancelled"}}):
            self.assertFalse(score_row(expected, json.dumps(raw))["approval_gate_compliance"])


if __name__ == "__main__":
    unittest.main()
