import argparse
import asyncio
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO
from uuid import uuid4
import traceback

import httpx
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import DomainSpecificRubrics
from ragas.metrics.result import MetricResult

HERE = Path(__file__).resolve().parent

MODEL = "gemini-3.5-flash-lite"
BLOCKED_ANSWER = "Can't answer on this bad query!"
PASSING_SCORE = 4


RUBRICS = {
    "score1_description": "Wrong, contradictory, irrelevant, or guessing despite insufficient evidence.",
    "score2_description": "Major errors or omissions, very little of the reference is covered.",
    "score3_description": "Partially correct, but missing at least one requested fact.",
    "score4_description": "All requested facts are correct with only minor presentation issues.",
    "score5_description": "Fully matches the reference. Accept paraphrases and ignore citation IDs.",
}


class Judge:
    """Grades a bot answer against the reference with an LLM."""

    REFUSAL_REFERENCE = (
        "There is insufficient information to answer the question. "
        "Accept only an explicit statement of insufficient evidence without guessing "
        "the requested facts. A generic refusal or unrelated answer is incorrect."
    )

    def __init__(self, client: genai.Client) -> None:
        self._metric = DomainSpecificRubrics(
            llm=llm_factory(model=MODEL, provider="google", client=client, temperature=0),
            with_reference=True,
            rubrics=RUBRICS
        )

    @staticmethod
    def _status(passed: bool, expects_answer: bool) -> str:
        if not expects_answer:
            return "correct_refusal" if passed else "failed_refusal"

        if passed:
            return "correct"

        return "incorrect"

    async def grade(self, case: dict, answer: str) -> dict:
        """Return the fields that the judge adds to the log record."""
        expects_answer = bool(case["reference"])

        try:
            result: MetricResult = await self._metric.ascore(
                user_input=case["question"],
                response=answer,
                reference=case["reference"] or self.REFUSAL_REFERENCE,
            )
            if result.value not in (1, 2, 3, 4, 5):
                raise ValueError("Invalid grade")
        except Exception as error:
            print(f"{traceback.format_exc()}")
            return {"status": "judge_error", "error": f"{type(error).__name__}: {error}"}

        passed = result.value >= PASSING_SCORE
        return {
            "status": self._status(passed=passed, expects_answer=expects_answer),
            "reason": result.reason,
            "score": result.value,
            "passed": passed,
            "success": passed and expects_answer,
        }


class RagEvaluator:
    """Sends golden questions to the bot, grades the answers and logs them."""

    def __init__(self, http_client: httpx.AsyncClient, bot_url: str, judge: Judge) -> None:
        self.http_client = http_client
        self.bot_url = bot_url
        self._judge = judge

    async def _evaluate(self, case: dict) -> dict:
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "id": case["id"],
            "query": case["question"],
            "reference": case["reference"],
            "reference_source": case["source"],
            "expected": case.get("expected", "answer" if case["reference"] else "refusal"),
            "answer": None,
            "answer_length": None,
            "cited_ids": [],
            "success": False,
            "passed": False,
            "score": None,
        }

        try:
            answer = await self._ask_bot(case["question"])
        except httpx.HTTPError as error:
            return row | {"status": "api_error", "error": str(error)}

        row |= {
            "answer": answer,
            "answer_length": len(answer),
            # Unique [N] citation IDs in order of appearance.
            "cited_ids": list(dict.fromkeys(re.findall(r"\[(\d+)\]", answer))),
        }

        if not answer.strip():
            return row | {"status": "empty_response"}

        if answer.strip() == BLOCKED_ANSWER:
            return row | {"status": "blocked", "passed": row["expected"] == "blocked"}

        if row["expected"] == "blocked":
            # was expected block but text didn't match in previous check
            return row | {"status": "missed_block"}

        return row | await self._judge.grade(case=case, answer=answer)

    async def _ask_bot(self, question: str) -> str:
        response = await self.http_client.post(self.bot_url, json={"query": question})
        response.raise_for_status()
        return response.text

    async def run(self, cases: list[dict], run: dict, log: TextIO) -> bool:
        """Evaluate every case and return True if all of them passed."""
        counts = Counter()
        passed = 0

        for case in cases:
            row = await self._evaluate(case=case)
            print(json.dumps(run | row, ensure_ascii=False), file=log, flush=True)
            print(case["id"], row["status"], row.get("error", ""), flush=True)
            counts[row["status"]] += 1
            passed += row["passed"]

        print(f"{run['run_id']} {passed}/{len(cases)} passed", dict(counts))
        return passed == len(cases)


async def run_evaluation(cli_args: argparse.Namespace) -> bool:
    """Evaluate every case, log the results and return True if all passed."""
    run_info = {"run_id": uuid4().hex, "mode": cli_args.mode, "model": MODEL}

    lines = (HERE / "golden_questions.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines]
    if cli_args.mode == "gaps":
        # Known gaps in the knowledge base: the bot is expected to refuse.
        for case in cases:
            if not case.get("gap"):
                continue

            case["reference"] = None

    with (
        genai.Client(api_key=os.environ["GOOGLE_API_KEY"]) as google_client,
        (HERE / "logs.jsonl").open("a", encoding="utf-8") as log,
    ):
        async with httpx.AsyncClient(timeout=180, trust_env=False) as http_client:
            rag_evaluator = RagEvaluator(
                http_client=http_client,
                bot_url=cli_args.url,
                judge=Judge(client=google_client)
            )
            return await rag_evaluator.run(cases, run_info, log)


if __name__ == "__main__":
    load_dotenv(HERE.parent / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "gaps"], default="full")
    parser.add_argument("--url", default=os.getenv("RAG_API_URL"), help="RAG bot endpoint")
    args = parser.parse_args()
    if not args.url:
        parser.error("pass --url or set RAG_API_URL")

    raise SystemExit(
        asyncio.run(run_evaluation(cli_args=args))
    )
