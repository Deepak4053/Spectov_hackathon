import unittest

from benchmark_cli import fixtures
from public.neuroroute import DATA, benchmark, calculate, run_inference


class InferenceTests(unittest.IsolatedAsyncioTestCase):
    def test_arithmetic_precedence_and_invalid_input(self):
        for expression, expected in [
            ("(17 + 7) * 3 - 4", 68), ("2 ^ 3 ^ 2", 512), ("-2 ^ 2", -4),
            ("2 ^ -2", 0.25), ("1 / 0", None), ("1 + bad", None),
            ("009 + 1", 10), ("1 +\n2", 3), ("1 2", None),
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), expected)

    async def test_direct_route_does_only_the_required_work(self):
        result = await run_inference("What is the capital of France?")
        self.assertEqual(result["status"], "Accepted")
        self.assertIn("Paris", result["answer"]["text"])
        self.assertEqual([node["component"] for node in result["nodes"]], ["estimate", "respond"])
        self.assertEqual(result["units"], 3)

    async def test_india_capital_variants_work_offline(self):
        prompts = [
            DATA["presets"][0]["prompt"], "What is India’s capital?",
            "Capital city of India?", "India capital?",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                result = await run_inference(prompt)
                self.assertEqual(result["answer"]["text"], "The capital of India is New Delhi.")
                self.assertEqual(result["status"], "Accepted")
                self.assertEqual(result["units"], 3)
                self.assertEqual(result["calls"], 0)

    async def test_refund_follow_up_retrieves_the_correct_source(self):
        prompt = DATA["presets"][7]["prompt"]
        initial = await run_inference(prompt)
        self.assertEqual(initial["status"], "Needs clarification")
        self.assertEqual(initial["answer"]["choices"], ["Annual plan", "Monthly subscription"])
        for reply, source, text in [
            ("Annual plan", "billing-annual", "14 calendar days"),
            ("Monthly subscription", "billing-monthly", "non-refundable"),
        ]:
            with self.subTest(reply=reply):
                result = await run_inference(f"{prompt}\nPlan: {reply}.")
                self.assertEqual(result["status"], "Verified")
                self.assertIn(text, result["answer"]["text"])
                self.assertEqual(result["answer"]["sources"][0]["id"], source)
                self.assertEqual(result["calls"], 0)

    async def test_expanded_search_grows_the_graph(self):
        result = await run_inference(DATA["presets"][3]["prompt"])
        self.assertTrue(result["escalated"])
        self.assertEqual(result["status"], "Verified")
        self.assertIn("365 days", result["answer"]["text"])
        self.assertEqual(result["answer"]["sources"][0]["id"], "security-audit")
        branch = next(node for node in result["nodes"] if node["component"] == "deep")
        parent = next(node for node in result["nodes"] if node["component"] == "verify")
        self.assertIn({"from": parent["id"], "to": branch["id"]}, result["edges"])

    async def test_budget_stop_preserves_the_limit(self):
        result = await run_inference(DATA["presets"][3]["prompt"], budget=12)
        self.assertEqual(result["status"], "Budget stop")
        self.assertTrue(any(node["component"] == "deep" and node["status"] == "skipped" for node in result["nodes"]))
        self.assertLessEqual(result["units"], result["budget"])

    async def test_runtime_estimates_apply_to_later_deadlines(self):
        history = {}
        await run_inference(DATA["presets"][0]["prompt"], history=history)
        self.assertIn("respond", history)
        history["respond"] = 95
        result = await run_inference(DATA["presets"][0]["prompt"], history=history, deadlineMs=50)
        self.assertEqual(result["status"], "Budget stop")

    async def test_gemini_opt_in_makes_one_bounded_call(self):
        attempts = []

        async def provider(prompt, timeout):
            attempts.append(prompt)
            self.assertIn("operating systems", prompt)
            self.assertTrue(0 < timeout <= 5000)
            return {"text": "An external answer.", "tokens": 71}

        prompt = "Why do operating systems use virtual memory?"
        result = await run_inference(prompt, provider=provider, deadlineMs=5000)
        self.assertEqual(result["status"], "External draft")
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["tokens"], 71)
        await run_inference(DATA["presets"][6]["prompt"], provider=provider)
        await run_inference(DATA["presets"][7]["prompt"], provider=provider)
        await run_inference(prompt, provider=provider, mode="fixed")
        self.assertEqual(attempts, [prompt])

    async def test_provider_failure_returns_an_abstention(self):
        async def provider(prompt, timeout):
            raise RuntimeError("quota")

        result = await run_inference("Explain virtual memory.", provider=provider)
        self.assertEqual(result["status"], "Abstained")
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["nodes"][-1]["status"], "failed")

    async def test_benchmark_preserves_the_case_results(self):
        result = await benchmark(fixtures(), repeats=3)
        misses = [row["name"] for row in result["rows"] if not row["adaptive"]["passed"] or not row["fixed"]["passed"]]
        self.assertEqual(misses, [])
        self.assertEqual(result["adaptive"]["calls"], 0)
        self.assertAlmostEqual(result["computeSaved"], 47.6923076923)


if __name__ == "__main__":
    unittest.main()
