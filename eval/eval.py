#!/usr/bin/env python3
"""
eval.py — Automated evaluation harness for Local-Eval-Stack.

Usage:
    python eval/eval.py run --model gemma-4-e4b --dataset eval/dataset.jsonl
    python eval/eval.py run --model llama-3.2-3b --use-rag
"""

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import click
import httpx
import mlflow
from jinja2 import Environment, FileSystemLoader
from openai import AzureOpenAI

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_DEFAULT_API_BASE = "http://localhost:8000"
_JUDGE_PROMPT = """\
You are an objective evaluator. Score the RESPONSE against the EXPECTED answer on a scale from 1 to 5:
5 = fully correct and complete
4 = mostly correct, minor omission
3 = partially correct
2 = mostly incorrect
1 = completely wrong or hallucinated

EXPECTED: {expected}
RESPONSE: {response}

Reply with ONLY a single integer (1-5).
"""


def _load_dataset(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _judge_score(client: AzureOpenAI, deployment: str, response: str, expected: str) -> int:
    completion = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "user",
                "content": _JUDGE_PROMPT.format(expected=expected, response=response),
            }
        ],
        max_tokens=5,
        temperature=0,
    )
    raw = completion.choices[0].message.content.strip()
    try:
        return max(1, min(5, int(raw)))
    except ValueError:
        return 1


@click.group()
def cli():
    pass


@cli.command()
@click.option("--model", required=True, help="Model ID as registered in the gateway.")
@click.option("--dataset", default="eval/dataset.jsonl", help="Path to .jsonl eval dataset.")
@click.option("--api-base", default=_DEFAULT_API_BASE, help="Base URL of the gateway.")
@click.option("--use-rag", is_flag=True, default=False, help="Enable RAG retrieval.")
@click.option("--azure-endpoint", envvar="AZURE_OPENAI_ENDPOINT", required=True)
@click.option("--azure-key", envvar="AZURE_OPENAI_API_KEY", required=True)
@click.option("--azure-deployment", envvar="AZURE_OPENAI_DEPLOYMENT", default="gpt-4o")
@click.option("--mlflow-uri", envvar="MLFLOW_TRACKING_URI", default="http://localhost:5000")
@click.option("--output", default="report.html", help="Path for the HTML report.")
def run(model, dataset, api_base, use_rag, azure_endpoint, azure_key, azure_deployment, mlflow_uri, output):
    """Run the full benchmark and produce an MLflow run + HTML report."""
    samples = _load_dataset(dataset)
    click.echo(f"Loaded {len(samples)} samples. Model: {model}. RAG: {use_rag}")

    judge = AzureOpenAI(azure_endpoint=azure_endpoint, api_key=azure_key, api_version="2024-02-01")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("local-eval-stack")

    results = []
    with mlflow.start_run(run_name=f"{model}-{'rag' if use_rag else 'base'}") as run_obj:
        mlflow.log_params({"model": model, "use_rag": use_rag, "dataset": dataset})

        for i, sample in enumerate(samples, 1):
            click.echo(f"  [{i}/{len(samples)}] {sample['id']} ...", nl=False)
            t0 = time.perf_counter()

            resp = httpx.post(
                f"{api_base}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": sample["prompt"]}],
                    "use_rag": use_rag,
                    "max_tokens": 256,
                },
                timeout=120.0,
            )
            resp.raise_for_status()
            latency_ms = (time.perf_counter() - t0) * 1000

            data = resp.json()
            response_text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            completion_tokens = usage.get("completion_tokens", 1)
            tokens_per_sec = completion_tokens / max(latency_ms / 1000, 0.001)

            score = _judge_score(judge, azure_deployment, response_text, sample["expected"])
            click.echo(f" score={score}/5  {latency_ms:.0f}ms  {tokens_per_sec:.1f}tok/s")

            results.append({
                "id": sample["id"],
                "prompt": sample["prompt"],
                "response": response_text,
                "expected": sample["expected"],
                "score": score,
                "latency_ms": latency_ms,
                "tokens_per_sec": tokens_per_sec,
            })

            mlflow.log_metrics(
                {
                    "score": score,
                    "latency_ms": latency_ms,
                    "tokens_per_sec": tokens_per_sec,
                },
                step=i,
            )

        avg_score = statistics.mean(r["score"] for r in results)
        avg_latency_ms = statistics.mean(r["latency_ms"] for r in results)
        avg_tokens_per_sec = statistics.mean(r["tokens_per_sec"] for r in results)

        mlflow.log_metrics({
            "avg_score": avg_score,
            "avg_latency_ms": avg_latency_ms,
            "avg_tokens_per_sec": avg_tokens_per_sec,
        })

        # Render HTML report
        env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
        template = env.get_template("report.html.j2")
        html = template.render(
            run_name=f"{model}-{'rag' if use_rag else 'base'}",
            run_id=run_obj.info.run_id,
            model=model,
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            results=results,
            avg_score=avg_score,
            avg_latency_ms=avg_latency_ms,
            avg_tokens_per_sec=avg_tokens_per_sec,
        )
        Path(output).write_text(html)
        mlflow.log_artifact(output)
        click.echo(f"\nReport saved to {output}  |  MLflow run: {run_obj.info.run_id}")


if __name__ == "__main__":
    cli()
