import json
import unittest
from pathlib import Path

from src.source_candidate_pool import (
    SOURCE_CANDIDATE_POOL_GUIDED_METHOD,
    SOURCE_CANDIDATE_POOL_SCOPE_METHOD,
    SELECTOR_VARIANT,
    build_candidate_pool,
    build_chunk_candidate_prompt,
    build_consolidation_prompt,
    build_failure_symptom_prompt,
    build_task_brief_prompt,
    make_trace_chunks,
    parse_chunk_candidate_response,
    parse_consolidation_response,
    parse_failure_symptom_response,
    parse_task_brief_response,
    select_source_candidate_pool_scope,
)
from src.final_localizer import localize_trace


def sample_trace(step_count=5):
    steps = []
    for step in range(step_count):
        actor = "WebSurfer" if step % 2 else "Orchestrator"
        role = actor
        content = f"Step {step} content."
        if step == 1:
            content = "I found a source but did not verify it."
        elif step == 2:
            content = "Move forward with the unverified source."
        elif step == 4:
            content = "Final answer accepted despite missing verification."
        steps.append(
            {
                "step": step,
                "actor": actor,
                "role": role,
                "target": None,
                "content": content,
            }
        )
    return {
        "trace_id": "hand_crafted::sample",
        "subset": "hand_crafted",
        "question": "Find the correct date and verify it.",
        "agents": ["Orchestrator", "WebSurfer", "Verifier"],
        "gold_agent": "WebSurfer",
        "gold_step": 1,
        "gold_reason": "GOLD_REASON_SHOULD_NOT_APPEAR",
        "agent_context": {"hidden": "AGENT_CONTEXT_SHOULD_NOT_APPEAR"},
        "ground_truth_answer": "GROUND_TRUTH_SHOULD_NOT_APPEAR",
        "answer": "ANSWER_SHOULD_NOT_APPEAR",
        "steps": steps,
    }


def task_brief():
    return {
        "task_brief": "Find and verify the date.",
        "requirements": [
            {"id": "R1", "requirement": "Find the correct date."},
            {"id": "R2", "requirement": "Verify the source."},
        ],
    }


def failure_symptoms():
    return [
        {
            "step": 4,
            "role": "Orchestrator",
            "actor": "Orchestrator",
            "summary": "Final answer accepted despite missing verification.",
            "evidence_quote": "missing verification",
        }
    ]


class SequentialClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("No fake response left.")
        return self.responses.pop(0)


class RecordingLocalizationClient:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return {
            "raw_text": json.dumps(
                {
                    "responsible_agent": "WebSurfer",
                    "decisive_step": 1,
                }
            ),
            "total_tokens": 13,
        }


class SourceCandidatePoolTests(unittest.TestCase):
    def test_method_constants_match_canonical_names(self):
        self.assertEqual(
            SOURCE_CANDIDATE_POOL_SCOPE_METHOD,
            "source_candidate_pool_scope",
        )
        self.assertEqual(
            SOURCE_CANDIDATE_POOL_GUIDED_METHOD,
            "source_candidate_pool_guided",
        )

    def test_chunks_are_deterministic_for_short_and_long_traces(self):
        short_chunks = make_trace_chunks(sample_trace(30), chunk_size=25, chunk_overlap=5)
        self.assertEqual(
            [(chunk["chunk_id"], chunk["start_step"], chunk["end_step"]) for chunk in short_chunks],
            [("0-29", 0, 29)],
        )

        long_chunks = make_trace_chunks(sample_trace(70), chunk_size=25, chunk_overlap=5)
        self.assertEqual(
            [(chunk["chunk_id"], chunk["start_step"], chunk["end_step"]) for chunk in long_chunks],
            [("0-24", 0, 24), ("20-44", 20, 44), ("40-64", 40, 64), ("60-69", 60, 69)],
        )

    def test_task_brief_parser_normalizes_and_truncates_requirements(self):
        raw_response = """Here is JSON:
```json
{
  "task_brief": "Find the date.",
  "requirements": [
    {"id": "x", "requirement": "Find the correct date."},
    {"id": "R9", "requirement": ""},
    {"id": "anything", "requirement": "Verify the source."},
    {"id": "R7", "requirement": "Return only the answer."}
  ]
}
```
"""

        parsed = parse_task_brief_response(raw_response, max_requirements=2)

        self.assertEqual(parsed["task_brief"], "Find the date.")
        self.assertEqual(
            parsed["requirements"],
            [
                {"id": "R1", "requirement": "Find the correct date."},
                {"id": "R2", "requirement": "Verify the source."},
            ],
        )

    def test_symptom_parser_filters_invalid_steps_dedupes_and_truncates(self):
        raw_response = json.dumps(
            {
                "failure_symptoms": [
                    {
                        "step": "step 4",
                        "summary": "Accepted without verification.",
                        "evidence_quote": "missing verification",
                    },
                    {
                        "step": 4,
                        "summary": "Duplicate.",
                        "evidence_quote": "duplicate",
                    },
                    {
                        "step": 999,
                        "summary": "Invalid.",
                        "evidence_quote": "invalid",
                    },
                    {
                        "step": 2,
                        "summary": "Committed too early.",
                        "evidence_quote": "Move forward",
                    },
                ]
            }
        )

        symptoms = parse_failure_symptom_response(raw_response, sample_trace(), max_symptoms=2)

        self.assertEqual([symptom["step"] for symptom in symptoms], [4, 2])
        self.assertEqual(symptoms[0]["role"], "Orchestrator")
        self.assertEqual(symptoms[0]["actor"], "Orchestrator")
        self.assertEqual(symptoms[0]["summary"], "Accepted without verification.")

    def test_chunk_candidate_parser_filters_invalid_fields(self):
        trace = sample_trace()
        chunk = make_trace_chunks(trace)[0]
        raw_response = json.dumps(
            {
                "source_action_candidates": [
                    {
                        "step": "step 1",
                        "reason": "Unverified source.",
                        "linked_requirement_ids": ["R1", "R9", "R2", "R1"],
                        "linked_symptom_steps": [4, 999, "step 4"],
                    },
                    {
                        "step": 999,
                        "reason": "Invalid step.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [4],
                    },
                ],
                "commitment_decision_candidates": [
                    {
                        "step": 2,
                        "reason": "Accepted unverified source.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": 1,
                        "reason": "Duplicate.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                ],
                "failed_recovery_candidates": [
                    {
                        "step": 3,
                        "reason": "Failed to recover.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": 4,
                        "reason": "Truncated by lane cap.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                ],
                "premature_termination_candidates": [],
            }
        )

        candidates = parse_chunk_candidate_response(
            raw_response,
            trace,
            chunk,
            task_brief(),
            failure_symptoms(),
            per_chunk_candidates=3,
        )

        self.assertEqual([candidate["step"] for candidate in candidates], [1, 2, 3])
        self.assertEqual(candidates[0]["role"], "WebSurfer")
        self.assertEqual(candidates[0]["actor"], "WebSurfer")
        self.assertEqual(candidates[0]["candidate_kind"], "source_action")
        self.assertEqual(candidates[0]["linked_requirement_ids"], ["R1", "R2"])
        self.assertEqual(candidates[0]["linked_symptom_steps"], [4])
        self.assertEqual(candidates[1]["candidate_kind"], "commitment_decision")
        self.assertEqual(candidates[2]["candidate_kind"], "failed_recovery")

    def test_candidate_pool_dedupes_by_step_and_preserves_priority(self):
        chunk_candidates = [
            {
                "chunk_id": "0-24",
                "start_step": 0,
                "end_step": 24,
                "candidate_steps": [
                    {
                        "step": 2,
                        "role": "Orchestrator",
                        "actor": "Orchestrator",
                        "candidate_kind": "commitment_decision",
                        "reason": "First reason.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    }
                ],
            },
            {
                "chunk_id": "20-44",
                "start_step": 20,
                "end_step": 44,
                "candidate_steps": [
                    {
                        "step": 2,
                        "role": "Orchestrator",
                        "actor": "Orchestrator",
                        "candidate_kind": "failed_recovery",
                        "reason": "Duplicate.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": 3,
                        "role": "WebSurfer",
                        "actor": "WebSurfer",
                        "candidate_kind": "source_action",
                        "reason": "Second unique candidate.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [4],
                    },
                ],
            },
        ]

        pool = build_candidate_pool(chunk_candidates, max_pool_candidates=5)

        self.assertEqual([candidate["step"] for candidate in pool], [2, 3])
        self.assertEqual(pool[0]["reason"], "First reason.")
        self.assertEqual(pool[0]["source_chunk_id"], "0-24")
        self.assertEqual(pool[1]["source_chunk_id"], "20-44")

    def test_consolidation_parser_accepts_only_candidate_pool_steps(self):
        candidate_pool = [
            {
                "step": 1,
                "role": "WebSurfer",
                "actor": "WebSurfer",
                "candidate_kind": "source_action",
                "source_chunk_id": "0-4",
                "linked_symptom_steps": [4],
            },
            {
                "step": 2,
                "role": "Orchestrator",
                "actor": "Orchestrator",
                "candidate_kind": "commitment_decision",
                "source_chunk_id": "0-4",
                "linked_symptom_steps": [4],
            },
        ]
        raw_response = json.dumps(
            {
                "selected_source_candidates": [
                    {
                        "step": 999,
                        "rank": 1,
                        "reason": "Invalid.",
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": "step 2",
                        "rank": 2,
                        "reason": "Committed too early.",
                        "linked_symptom_steps": [4, 999],
                    },
                    {
                        "step": 2,
                        "rank": 3,
                        "reason": "Duplicate.",
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": 1,
                        "rank": 4,
                        "reason": "Unverified source.",
                        "linked_symptom_steps": [4],
                    },
                ]
            }
        )

        selected = parse_consolidation_response(raw_response, candidate_pool, k=2)

        self.assertEqual([candidate["step"] for candidate in selected], [2, 1])
        self.assertEqual(selected[0]["role"], "Orchestrator")
        self.assertEqual(selected[0]["linked_symptom_steps"], [4])

    def test_chunk_prompt_uses_high_recall_candidate_lanes(self):
        prompt = build_chunk_candidate_prompt(
            sample_trace(),
            task_brief(),
            failure_symptoms(),
            make_trace_chunks(sample_trace())[0],
        )

        self.assertIn("high-recall harvesting stage, not final ranking", prompt)
        self.assertIn("Err on the side of including plausible", prompt)
        self.assertIn("The global consolidation stage will filter", prompt)
        self.assertIn("source_action_candidates", prompt)
        self.assertIn("commitment_decision_candidates", prompt)
        self.assertIn("failed_recovery_candidates", prompt)
        self.assertIn("premature_termination_candidates", prompt)
        self.assertIn("Actively look for decisive omissions", prompt)
        self.assertIn("Actively look for controller/Orchestrator commitment decisions", prompt)

    def test_select_scope_uses_only_consolidated_candidates_for_selected_steps(self):
        task_output = json.dumps(
            {
                "task_brief": "Find and verify the date.",
                "requirements": [
                    {"id": "R1", "requirement": "Find the date."},
                    {"id": "R2", "requirement": "Verify the date."},
                ],
            }
        )
        symptom_output = json.dumps(
            {
                "failure_symptoms": [
                    {
                        "step": 4,
                        "summary": "Final answer accepted without verification.",
                        "evidence_quote": "missing verification",
                    }
                ]
            }
        )
        chunk_output = json.dumps(
            {
                "source_action_candidates": [
                    {
                        "step": 1,
                        "reason": "Source was not verified.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                ],
                "commitment_decision_candidates": [
                    {
                        "step": 2,
                        "reason": "Committed to unverified source.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    },
                ],
                "failed_recovery_candidates": [],
                "premature_termination_candidates": [],
            }
        )
        consolidation_output = json.dumps(
            {
                "selected_source_candidates": [
                    {
                        "step": 2,
                        "rank": 1,
                        "reason": "The controller committed to the unverified source.",
                        "linked_symptom_steps": [4],
                    },
                    {
                        "step": 1,
                        "rank": 2,
                        "reason": "The source was not verified.",
                        "linked_symptom_steps": [4],
                    }
                ]
            }
        )
        client = SequentialClient(
            [
                {"raw_text": task_output, "total_tokens": 3},
                {"raw_text": symptom_output, "total_tokens": 5},
                {"raw_text": chunk_output, "total_tokens": 7},
                {"raw_text": consolidation_output, "total_tokens": 11},
            ]
        )

        row = select_source_candidate_pool_scope(sample_trace(), client=client, k=5)
        raw_debug = json.loads(row["raw_response"])

        self.assertEqual(len(client.prompts), 4)
        self.assertIn("task brief", client.prompts[0])
        self.assertIn("visible failure symptoms", client.prompts[1])
        self.assertIn("source-candidate harvesting", client.prompts[2])
        self.assertIn("global candidate consolidation", client.prompts[3])
        self.assertEqual(row["method"], SOURCE_CANDIDATE_POOL_SCOPE_METHOD)
        self.assertEqual(row["selected_steps_priority"], [2, 1])
        self.assertEqual(row["selected_steps"], [1, 2])
        self.assertEqual(row["scope_tokens"], 26)
        self.assertEqual(row["status"], "success")
        self.assertEqual(row["stage_errors"], [])
        self.assertEqual(raw_debug["selector"], SOURCE_CANDIDATE_POOL_SCOPE_METHOD)
        self.assertEqual(raw_debug["selector_variant"], SELECTOR_VARIANT)
        self.assertEqual(
            [candidate["step"] for candidate in raw_debug["candidate_pool_priority"]],
            [1, 2],
        )
        self.assertEqual(
            [
                candidate["step"]
                for candidate in raw_debug["selected_source_candidates_priority"]
            ],
            [2, 1],
        )
        self.assertEqual(raw_debug["selected_steps_priority"], [2, 1])
        self.assertEqual(raw_debug["selected_steps"], [1, 2])
        self.assertEqual(raw_debug["raw_task_brief_output"], task_output)
        self.assertEqual(raw_debug["raw_symptom_output"], symptom_output)
        self.assertEqual(raw_debug["raw_chunk_outputs"][0]["raw_output"], chunk_output)
        self.assertEqual(
            [candidate["step"] for candidate in raw_debug["chunk_candidates"][0]["candidate_lanes"]["source_action_candidates"]],
            [1],
        )
        self.assertEqual(
            [candidate["step"] for candidate in raw_debug["chunk_candidates"][0]["candidate_lanes"]["commitment_decision_candidates"]],
            [2],
        )
        self.assertEqual(raw_debug["raw_consolidation_output"], consolidation_output)

    def test_task_brief_failure_falls_back_and_continues(self):
        symptom_output = json.dumps({"failure_symptoms": []})
        chunk_output = json.dumps(
            {
                "source_action_candidates": [
                    {
                        "step": 1,
                        "reason": "Source was not verified.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [],
                    }
                ],
                "commitment_decision_candidates": [],
                "failed_recovery_candidates": [],
                "premature_termination_candidates": [],
            }
        )
        consolidation_output = json.dumps(
            {
                "selected_source_candidates": [
                    {
                        "step": 1,
                        "rank": 1,
                        "reason": "The source was not verified.",
                        "linked_symptom_steps": [],
                    }
                ]
            }
        )
        client = SequentialClient(
            [
                {"raw_text": "not json", "total_tokens": 3},
                {"raw_text": symptom_output, "total_tokens": 5},
                {"raw_text": chunk_output, "total_tokens": 7},
                {"raw_text": consolidation_output, "total_tokens": 11},
            ]
        )

        row = select_source_candidate_pool_scope(sample_trace(), client=client, k=5)
        raw_debug = json.loads(row["raw_response"])

        self.assertEqual(row["status"], "partial_success")
        self.assertEqual(row["selected_steps"], [1])
        self.assertEqual(row["selected_steps_priority"], [1])
        self.assertIn("task_brief:", row["stage_errors"][0])
        self.assertEqual(raw_debug["task_brief"]["task_brief"], sample_trace()["question"])
        self.assertEqual(raw_debug["task_brief"]["requirements"], [])
        self.assertIn("task_brief:", raw_debug["errors"][0])

    def test_symptom_failure_continues_with_empty_symptoms(self):
        task_output = json.dumps(
            {
                "task_brief": "Find and verify the date.",
                "requirements": [{"id": "R1", "requirement": "Verify the date."}],
            }
        )
        chunk_output = json.dumps(
            {
                "source_action_candidates": [
                    {
                        "step": 1,
                        "reason": "Source was not verified.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [4],
                    }
                ],
                "commitment_decision_candidates": [],
                "failed_recovery_candidates": [],
                "premature_termination_candidates": [],
            }
        )
        consolidation_output = json.dumps(
            {
                "selected_source_candidates": [
                    {
                        "step": 1,
                        "rank": 1,
                        "reason": "The source was not verified.",
                        "linked_symptom_steps": [4],
                    }
                ]
            }
        )
        client = SequentialClient(
            [
                {"raw_text": task_output, "total_tokens": 3},
                {"raw_text": "not json", "total_tokens": 5},
                {"raw_text": chunk_output, "total_tokens": 7},
                {"raw_text": consolidation_output, "total_tokens": 11},
            ]
        )

        row = select_source_candidate_pool_scope(sample_trace(), client=client, k=5)
        raw_debug = json.loads(row["raw_response"])

        self.assertEqual(row["status"], "partial_success")
        self.assertEqual(row["selected_steps"], [1])
        self.assertEqual(row["selected_steps_priority"], [1])
        self.assertIn("failure_symptoms:", row["stage_errors"][0])
        self.assertEqual(raw_debug["failure_symptoms"], [])
        self.assertEqual(raw_debug["candidate_pool_priority"][0]["linked_symptom_steps"], [])
        self.assertEqual(
            raw_debug["selected_source_candidates_priority"][0]["linked_symptom_steps"],
            [],
        )
        self.assertIn("failure_symptoms:", raw_debug["errors"][0])

    def test_failed_chunk_is_recorded_and_remaining_chunks_continue(self):
        task_output = json.dumps(
            {
                "task_brief": "Find and verify the date.",
                "requirements": [{"id": "R1", "requirement": "Verify the date."}],
            }
        )
        symptom_output = json.dumps(
            {
                "failure_symptoms": [
                    {
                        "step": 34,
                        "summary": "Final answer accepted without verification.",
                        "evidence_quote": "Step 34",
                    }
                ]
            }
        )
        second_chunk_output = json.dumps(
            {
                "source_action_candidates": [],
                "commitment_decision_candidates": [],
                "failed_recovery_candidates": [
                    {
                        "step": 21,
                        "reason": "The system did not recover.",
                        "linked_requirement_ids": ["R1"],
                        "linked_symptom_steps": [34],
                    }
                ],
                "premature_termination_candidates": [],
            }
        )
        consolidation_output = json.dumps(
            {
                "selected_source_candidates": [
                    {
                        "step": 21,
                        "rank": 1,
                        "reason": "The recovery failure caused the final symptom.",
                        "linked_symptom_steps": [34],
                    }
                ]
            }
        )
        client = SequentialClient(
            [
                {"raw_text": task_output, "total_tokens": 3},
                {"raw_text": symptom_output, "total_tokens": 5},
                {"raw_text": "not json", "total_tokens": 7},
                {"raw_text": second_chunk_output, "total_tokens": 11},
                {"raw_text": consolidation_output, "total_tokens": 13},
            ]
        )

        row = select_source_candidate_pool_scope(sample_trace(35), client=client, k=5)
        raw_debug = json.loads(row["raw_response"])

        self.assertEqual(row["status"], "partial_success")
        self.assertEqual(row["selected_steps"], [21])
        self.assertEqual(row["selected_steps_priority"], [21])
        self.assertIn("chunk 0-24:", row["stage_errors"][0])
        self.assertEqual([candidate["step"] for candidate in raw_debug["candidate_pool_priority"]], [21])
        self.assertEqual(raw_debug["chunk_candidates"][0]["candidate_steps"], [])
        self.assertIn("error", raw_debug["chunk_candidates"][0])
        self.assertIn("chunk 0-24:", raw_debug["errors"][0])

    def test_no_candidates_returns_error_empty_selection(self):
        task_output = json.dumps(
            {
                "task_brief": "Find and verify the date.",
                "requirements": [{"id": "R1", "requirement": "Verify the date."}],
            }
        )
        symptom_output = json.dumps({"failure_symptoms": []})
        chunk_output = json.dumps(
            {
                "source_action_candidates": [],
                "commitment_decision_candidates": [],
                "failed_recovery_candidates": [],
                "premature_termination_candidates": [],
            }
        )
        client = SequentialClient(
            [
                {"raw_text": task_output, "total_tokens": 3},
                {"raw_text": symptom_output, "total_tokens": 5},
                {"raw_text": chunk_output, "total_tokens": 7},
            ]
        )

        row = select_source_candidate_pool_scope(sample_trace(), client=client, k=5)
        raw_debug = json.loads(row["raw_response"])

        self.assertEqual(len(client.prompts), 3)
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["selected_steps"], [])
        self.assertEqual(row["selected_steps_priority"], [])
        self.assertEqual(row["stage_errors"], [])
        self.assertEqual(row["error"], "No selected source candidates produced.")
        self.assertEqual(raw_debug["selected_steps_priority"], [])
        self.assertEqual(raw_debug["candidate_pool_priority"], [])
        self.assertEqual(raw_debug["errors"], [])

    def test_final_localizer_uses_selected_steps_not_priority_diagnostics(self):
        trace = sample_trace()
        scope_row = {
            "selected_steps": [1, 2],
            "selected_steps_priority": [2, 1],
        }
        client = RecordingLocalizationClient()

        row = localize_trace(
            trace,
            selected_steps=scope_row["selected_steps"],
            client=client,
            method=SOURCE_CANDIDATE_POOL_GUIDED_METHOD,
        )

        prompt = client.prompts[0]
        self.assertEqual(row["method"], SOURCE_CANDIDATE_POOL_GUIDED_METHOD)
        self.assertEqual(row["selected_steps"], [1, 2])
        self.assertLess(
            prompt.index("STEP 1 | actor=WebSurfer"),
            prompt.index("STEP 2 | actor=Orchestrator"),
        )

    def test_prompts_exclude_gold_and_evaluation_metadata(self):
        trace = sample_trace()
        chunk = make_trace_chunks(trace)[0]
        prompts = [
            build_task_brief_prompt(trace),
            build_failure_symptom_prompt(trace, task_brief()),
            build_chunk_candidate_prompt(trace, task_brief(), failure_symptoms(), chunk),
            build_consolidation_prompt(
                trace,
                task_brief(),
                failure_symptoms(),
                [
                    {
                        "step": 1,
                        "role": "WebSurfer",
                        "actor": "WebSurfer",
                        "candidate_kind": "source_action",
                        "source_chunk_id": "0-4",
                        "reason": "Unverified source.",
                        "linked_requirement_ids": ["R2"],
                        "linked_symptom_steps": [4],
                    }
                ],
            ),
        ]

        for prompt in prompts:
            self.assertNotIn("GOLD_REASON_SHOULD_NOT_APPEAR", prompt)
            self.assertNotIn("GROUND_TRUTH_SHOULD_NOT_APPEAR", prompt)
            self.assertNotIn("AGENT_CONTEXT_SHOULD_NOT_APPEAR", prompt)
            self.assertNotIn("ANSWER_SHOULD_NOT_APPEAR", prompt)

    def test_notebook_json_is_valid(self):
        notebook_path = Path("notebooks/06_source_candidate_pool_scope.ipynb")
        with notebook_path.open(encoding="utf-8") as notebook_file:
            parsed = json.load(notebook_file)
        self.assertIn("cells", parsed)

    def test_guided_method_constant_matches_required_output_name(self):
        self.assertEqual(SOURCE_CANDIDATE_POOL_GUIDED_METHOD, "source_candidate_pool_guided")


if __name__ == "__main__":
    unittest.main()
