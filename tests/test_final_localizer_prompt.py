import unittest

from src.final_localizer import build_localization_prompt


FINAL_JSON_REMINDER = (
    "Return only the JSON object now. Do not include markdown, explanation, "
    "or extra text."
)


def sample_trace():
    return {
        "dataset": "who_when",
        "trace_id": "sample",
        "subset": "hand_crafted",
        "question_id": "q1",
        "source_file": "sample.json",
        "question": "Find the release date.",
        "agents": ["Orchestrator", "WebSurfer", "Verifier"],
        "steps": [
            {
                "step": 1,
                "actor": "Orchestrator",
                "role": "Orchestrator (-> WebSurfer)",
                "target": "WebSurfer",
                "content": "Please search for the release date.",
            },
            {
                "step": 2,
                "actor": "WebSurfer",
                "role": "WebSurfer",
                "target": None,
                "content": "I found source A but did not verify it.",
            },
            {
                "step": 3,
                "actor": "Verifier",
                "role": "Verifier",
                "target": None,
                "content": "The answer is inconsistent with the source.",
            },
        ],
        "agent_context": {"private": "AGENT_CONTEXT_SHOULD_NOT_APPEAR"},
        "gold_agent": "Verifier",
        "gold_step": 3,
        "gold_reason": "GOLD_REASON_SHOULD_NOT_APPEAR",
        "ground_truth_answer": "GROUND_TRUTH_SHOULD_NOT_APPEAR",
    }


class FinalLocalizerPromptTests(unittest.TestCase):
    def test_prompt_uses_strict_decisive_step_criteria(self):
        prompt = build_localization_prompt(sample_trace(), selected_steps=None)

        self.assertIn(
            "earliest consequential step where the mistake was introduced or "
            "made unavoidable",
            prompt,
        )
        self.assertIn(
            "Fault: the step contains a real mistake, invalid action, wrong "
            "assumption, or decisive omission.",
            prompt,
        )
        self.assertIn(
            "Primacy: it is earlier than downstream manifestations or "
            "symptoms of the same problem.",
            prompt,
        )
        self.assertIn(
            "Decisiveness: correcting this step would likely prevent or "
            "materially change the failed outcome.",
            prompt,
        )
        self.assertIn(
            "Do not choose a later symptom or manifestation step if an "
            "earlier step introduced the same failure.",
            prompt,
        )
        self.assertIn(
            "Do not choose a merely suspicious step if it was corrected later "
            "or did not affect the final failure.",
            prompt,
        )
        self.assertNotIn("introduced, exposed, or made unavoidable", prompt)
        self.assertNotIn("became observable", prompt)

    def test_direct_prompt_has_no_reference_block(self):
        prompt = build_localization_prompt(sample_trace(), selected_steps=None)

        self.assertNotIn("Reference steps flagged for special attention:", prompt)
        self.assertNotIn("Analysis priority:", prompt)
        self.assertTrue(prompt.endswith(FINAL_JSON_REMINDER))

    def test_scoped_prompt_includes_selected_step_content(self):
        prompt = build_localization_prompt(sample_trace(), selected_steps=[1, 2])
        reference_block = prompt.split(
            "Reference steps flagged for special attention:\n",
            maxsplit=1,
        )[1].split("\n\nAnalysis priority:", maxsplit=1)[0]

        self.assertLess(
            prompt.index("Execution trace:"),
            prompt.index("Reference steps flagged for special attention:"),
        )
        self.assertIn(
            "STEP 1 | actor=Orchestrator | role=Orchestrator (-> WebSurfer) "
            "| target=WebSurfer\nPlease search for the release date.",
            reference_block,
        )
        self.assertIn(
            "STEP 2 | actor=WebSurfer | role=WebSurfer\n"
            "I found source A but did not verify it.",
            reference_block,
        )
        self.assertNotIn("GOLD_REASON_SHOULD_NOT_APPEAR", prompt)
        self.assertNotIn("GROUND_TRUTH_SHOULD_NOT_APPEAR", prompt)
        self.assertNotIn("AGENT_CONTEXT_SHOULD_NOT_APPEAR", prompt)
        self.assertTrue(prompt.endswith(FINAL_JSON_REMINDER))

    def test_invalid_selected_step_does_not_crash_prompt_building(self):
        prompt = build_localization_prompt(sample_trace(), selected_steps=[999])

        self.assertIn("Reference steps flagged for special attention:", prompt)
        self.assertIn("No valid selected steps were found in this trace.", prompt)
        self.assertTrue(prompt.endswith(FINAL_JSON_REMINDER))


if __name__ == "__main__":
    unittest.main()
