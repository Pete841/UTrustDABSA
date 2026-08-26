#!/usr/bin/env python3
"""main.py -- CLI entry point.

Example:
    python3 main.py crawl                          # cold-start: extract everything, no bound
    python3 main.py crawl --max-posts-per-group 500 # stop each group after 500 posts
    python3 main.py crawl --oldest-post-days 30      # only the last month per group
    python3 main.py crawl --log_dir other/dir        # write logs somewhere other than the default .logs/
    python3 main.py recrawl                          # keyword-search recrawl (configs/recrawl_keywords.yml),
                                                       # reaches further into a group's history than `crawl`'s feed scroll can
    python3 main.py recrawl --max-posts-per-query 20  # stop each keyword search after 20 posts
    python3 main.py cold_start crawl --max-posts-per-group 500 --max-posts-per-query 20
                                                       # crawl, then (only if it succeeded) recrawl -- one invocation
    python3 main.py cold_start preprocess             # validate golden + build preprocessed/unlabeled/unlabeled.parquet
                                                       # + stage a golden-candidate queue under preprocessed/golden/_pending/
    python3 main.py pipe --group UEH_NhomHocTap --period week --backend api --backend-url <user>/<space or https://xxxx.gradio.live>
                                                       # operate the pipeline for one group over a recent window:
                                                       # crawl -> preprocess -> infer+explain -> dashboard (outputs/pipe/)
    python3 main.py expand_gold draft --queue-csv data/preprocessed/golden/_pending/candidates_<ts>.csv
                                                       # LLM-draft labels for that queue via Ollama, write an
                                                       # Excel workbook for human review (needs Ollama running)
    python3 main.py expand_gold import --review-xlsx <reviewed>.xlsx --candidates-csv <queue>.csv
                                                       # after a human has reviewed the workbook: append KEEP rows
                                                       # into data/preprocessed/golden/train.parquet (val/test untouched)

Every run writes to --log_dir (default .logs/) as <command>_<timestamp>.log,
alongside the usual console output. Any uncaught error is logged with its
full traceback before the process exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_ROOT))

from utils import log_utils  # noqa: E402
from models import cli_args  # noqa: E402 -- pure argparse, no torch/transformers (see models/cli_args.py docstring); safe to import eagerly here

# crawlers (selenium) and preprocessors.preparers (datasketch/fasttext) pull in
# dependencies a GPU/annotation-only machine has no reason to install, so both
# are imported lazily inside the commands that actually need them.


################################################################################
# CRAWL / RECRAWL
################################################################################


def cmd_crawl(args: argparse.Namespace) -> None:
    import crawlers

    crawlers.extract(
        stage="cold_start",
        max_posts_per_group=args.max_posts_per_group,
        oldest_post_days=args.oldest_post_days,
        disable_dev_shm=args.disable_dev_shm,
    )


def cmd_recrawl(args: argparse.Namespace) -> None:
    import crawlers

    crawlers.extract(
        stage="recrawl",
        max_posts_per_query=args.max_posts_per_query,
        disable_dev_shm=args.disable_dev_shm,
    )


################################################################################
# PIPE
################################################################################


def cmd_pipe(args: argparse.Namespace) -> None:
    """Operate the pipeline for one Facebook group over a recent window:
    crawl -> preprocess -> infer+explain -> dashboard. See pipes/run.py."""
    from pipes.run import run_pipe

    run_pipe(args)


################################################################################
# COLD_START: CRAWL / PREPROCESS / TRAIN
################################################################################


def cmd_cold_start_crawl(args: argparse.Namespace) -> None:
    """crawl then recrawl, one invocation. crawl's exception (if any)
    propagates straight out -- recrawl is never reached on a failed crawl."""
    import crawlers

    crawlers.extract(
        stage="cold_start",
        max_posts_per_group=args.max_posts_per_group,
        oldest_post_days=args.oldest_post_days,
        disable_dev_shm=args.disable_dev_shm,
    )
    crawlers.extract(
        stage="recrawl",
        max_posts_per_query=args.max_posts_per_query,
        disable_dev_shm=args.disable_dev_shm,
    )


def cmd_cold_start_preprocess(args: argparse.Namespace) -> None:
    """Validate golden, then clean/dedup/select/filter the raw pool into
    preprocessed/unlabeled/unlabeled.parquet + a golden-candidate queue --
    see preprocessors.preparers's module docstring for the full pipeline."""
    from preprocessors import preparers

    preparers.prepare_all(root=args.root)


def cmd_cold_start_train(args: argparse.Namespace) -> None:
    """Trains UTrustDABSA, the main joint model (models/train.py)."""
    from models import train as joint_train

    joint_train.train(args)


################################################################################
# COLD_START: EVALUATE / PREDICT / EXPLAIN
################################################################################


def _save_result(args: argparse.Namespace, result: dict, default_name: str, filename: str) -> None:
    """Prints the result and persists it to
    <--output-dir or outputs/<default_name>/>/<filename>."""
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out_dir = args.output_dir or (args.root / "outputs" / default_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Result written -> %s", out_dir / filename)


def _load_utrustdabsa_for_inference(checkpoint: Path, model_name: str):
    """Shared by cmd_cold_start_evaluate/predict/explain. Tokenizer comes
    from the checkpoint's own model_name (not --model-name's default) so a
    checkpoint trained on one backbone never gets tokenized with another's."""
    import torch

    from models import infer
    from models.train import load_tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = infer.load_model(checkpoint, model_name, device)
    tokenizer = load_tokenizer(ckpt.get("model_name", model_name))
    return infer, model, tokenizer, device


def cmd_cold_start_evaluate(args: argparse.Namespace) -> None:
    """Evaluates a trained UTrustDABSA checkpoint end-to-end on
    golden/test.parquet, using the same shared_eval.py metric code the
    baselines use (models/infer.py's evaluate_test_set)."""
    infer, model, tokenizer, device = _load_utrustdabsa_for_inference(args.checkpoint, args.model_name)
    metrics = infer.evaluate_test_set(model, tokenizer, args.root, args.batch_size, args.max_length, device=device, max_examples=args.max_test_examples, dataset=args.dataset)
    _save_result(args, metrics, "utrustdabsa", "evaluate.json")


def cmd_cold_start_predict(args: argparse.Namespace) -> None:
    """Runs a trained UTrustDABSA checkpoint on one pre-tokenized sentence
    (ad-hoc/demo -- for the full test set, use `cold_start evaluate`)."""
    infer, model, tokenizer, device = _load_utrustdabsa_for_inference(args.checkpoint, args.model_name)
    result = infer.predict(model, tokenizer, args.tokens.split(), args.max_length, device=device)
    _save_result(args, result, "utrustdabsa", "predict.json")


def cmd_cold_start_explain(args: argparse.Namespace) -> None:
    """Two modes on one subcommand, switched by --check-method:
    --tokens (no --check-method): models/explain.py's explain() -- 3-part
    explanation (span/BIO, Aspect IG, Sentiment IG) for one pre-tokenized
    sentence.
    --check-method (no --tokens): models/check_explain.py's
    evaluate_explanations() -- comprehensiveness/sufficiency/completeness/
    sanity faithfulness scores for the Aspect/Sentiment IG explanations,
    aggregated over golden/<--dataset>.parquet (default "test", 314 rows)."""
    infer, model, tokenizer, device = _load_utrustdabsa_for_inference(args.checkpoint, args.model_name)
    if args.check_method:
        if args.tokens:
            raise SystemExit("--tokens and --check-method are mutually exclusive.")
        from models import check_explain

        result = check_explain.evaluate_explanations(
            model,
            tokenizer,
            args.root,
            args.check_method,
            args.top_k,
            args.n_steps,
            args.sanity_sample_size,
            args.max_test_examples,
            args.batch_size,
            device=device,
            dataset=args.dataset,
            baseline=args.baseline,
        )
        _save_result(args, result, "utrustdabsa", "check_explain.json")
    else:
        if not args.tokens:
            raise SystemExit("Either --tokens (explain one sentence) or --check-method (test on golden/test) is required.")
        from models import explain

        result = explain.explain(model, tokenizer, args.tokens.split(), args.max_length, device=device, n_steps=args.n_steps, baseline=args.baseline)
        _save_result(args, result, "utrustdabsa", "explain.json")


################################################################################
# COLD_START: BASELINES (semeval / ueh-multitask / llm-zeroshot)
################################################################################


def cmd_cold_start_baseline_semeval_train_ate(args: argparse.Namespace) -> None:
    from models.baselines import pipeline_semeval

    pipeline_semeval.train_ate(args)


def cmd_cold_start_baseline_semeval_train_classifier(args: argparse.Namespace) -> None:
    from models.baselines import pipeline_semeval

    pipeline_semeval.train_classifier(args)


def cmd_cold_start_baseline_semeval_evaluate(args: argparse.Namespace) -> None:
    from models.baselines import pipeline_semeval

    metrics = pipeline_semeval.evaluate_end_to_end(args)
    _save_result(args, metrics, "baseline_pipeline_semeval", "evaluate.json")


def cmd_cold_start_baseline_ueh_multitask_train(args: argparse.Namespace) -> None:
    from models.baselines import ueh_multitask

    ueh_multitask.train(args)


def cmd_cold_start_baseline_ueh_multitask_evaluate(args: argparse.Namespace) -> None:
    from models.baselines import ueh_multitask

    metrics = ueh_multitask.evaluate(args)
    _save_result(args, metrics, "baseline_ueh_multitask", "evaluate.json")


def cmd_cold_start_baseline_llm_zeroshot(args: argparse.Namespace) -> None:
    from models.baselines import llm_zeroshot

    if not args.local and not args.api_key:
        raise SystemExit("--api-key is required unless --local is set (API mode needs a Gemini key; --local uses Ollama instead).")
    if args.guideline_path is None:
        from utils.constants import ANNOTATION_GUIDELINE_PATH

        args.guideline_path = ANNOTATION_GUIDELINE_PATH
    metrics = llm_zeroshot.run(args)
    _save_result(args, metrics, "baseline_llm_zeroshot", "evaluate.json")


################################################################################
# EXPAND_GOLD
################################################################################


def cmd_expand_gold_draft(args: argparse.Namespace) -> None:
    """LLM-drafts labels for a gold-expansion candidate queue (produced by
    `cold_start preprocess`) and writes an Excel workbook for human review.
    Needs a running Ollama server -- not something `cold_start preprocess`
    can assume, so this is its own command rather than auto-chained."""
    import pandas as pd

    from preprocessors import labelers

    candidates = pd.read_csv(args.queue_csv, dtype=str, keep_default_na=False)
    drafted = labelers.draft_pseudo_labels(
        candidates,
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        sleep_sec=args.sleep_sec,
        num_ctx=args.num_ctx,
    )
    output_path = args.output_xlsx or (
        Path(args.queue_csv).parent / f"{Path(args.queue_csv).stem}_review.xlsx"
    )
    labelers.export_for_review(drafted, output_path)
    logging.info("Drafted %d row(s) -> %s", len(drafted), output_path)


def cmd_expand_gold_import(args: argparse.Namespace) -> None:
    """After a human has reviewed the workbook from `expand_gold draft`:
    appends keep_drop=="KEEP" rows into data/preprocessed/golden/
    train.parquet (val.parquet/test.parquet are never touched). Refuses
    (writes nothing) if any reviewed row's sample_id belongs to val/test."""
    from preprocessors import labelers

    labelers.import_reviewed_labels(
        review_xlsx_path=args.review_xlsx,
        candidates_csv_path=args.candidates_csv,
        golden_dir=args.root / "data" / "preprocessed" / "golden",
        cleanup=not args.no_cleanup,
    )


################################################################################
# ARGPARSE HELPERS
################################################################################


def _add_max_posts_per_group_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-posts-per-group",
        type=int,
        default=None,
        help="Stop each group after this many posts (default: unbounded -- crawl until the feed is exhausted).",
    )


def _add_max_posts_per_query_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-posts-per-query",
        type=int,
        default=None,
        help="Stop each keyword search after this many posts (default: unbounded -- until that search's results are exhausted).",
    )


def _add_oldest_post_days_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--oldest-post-days",
        type=float,
        default=None,
        help="Only keep posts from the last N days per group (default: unbounded). Best-effort: a post whose age can't be parsed is never treated as out-of-window.",
    )


def _add_disable_dev_shm_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--disable-dev-shm-usage",
        dest="disable_dev_shm",
        action="store_true",
        default=False,
        help="Force Chrome onto disk instead of /dev/shm -- a stability workaround for containers with a small/missing /dev/shm. Off by default; only needed in such containers.",
    )


################################################################################
# ARGUMENT PARSER
################################################################################


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Main CLI.")
    parser.add_argument(
        "--log_dir",
        type=Path,
        default=SRC_ROOT / log_utils.DEFAULT_LOG_DIR_NAME,
        help=f"Directory for log files (default: {log_utils.DEFAULT_LOG_DIR_NAME}/).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=SRC_ROOT,
        help="Data root for cold_start preprocess / expand_gold import (default: this script's own "
        "directory). Only the data/ tree under it is affected -- code/configs (guideline, label_maps) "
        "always come from this script's own src/configs/, regardless of --root. Override for an "
        "isolated test run against a scratch data/ tree without touching the real one.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_crawl = sub.add_parser("crawl", help="Cold-start crawl: extract every comment from the configured group feeds.")
    _add_max_posts_per_group_arg(p_crawl)
    _add_oldest_post_days_arg(p_crawl)
    _add_disable_dev_shm_arg(p_crawl)
    p_crawl.set_defaults(func=cmd_crawl)

    p_recrawl = sub.add_parser(
        "recrawl",
        help="Keyword-search recrawl (configs/recrawl_keywords.yml): searches inside each group instead of "
        "scrolling its feed, reaching posts the feed-scroll `crawl` command can't scroll back far enough to find.",
    )
    _add_max_posts_per_query_arg(p_recrawl)
    _add_disable_dev_shm_arg(p_recrawl)
    p_recrawl.set_defaults(func=cmd_recrawl)

    p_pipe = sub.add_parser(
        "pipe",
        help="Operate the pipeline for one Facebook group over a recent window: crawl (time-scoped by "
        "--period) -> preprocess -> infer+explain (models/infer.py + models/explain.py, local or via a "
        "deployed Hugging Face Space) -> an interactive HTML/PDF dashboard (visualizers/). Distinct from "
        "cold_start, which bootstraps/trains against the full unbounded corpus.",
    )
    p_pipe.add_argument("--group", required=True, help="Must match a group_name in configs/facebook_groups.yml.")
    p_pipe.add_argument("--period", choices=["day", "week", "month", "quarter"], default="week", help="How far back to crawl (maps to oldest_post_days: 1/7/30/90).")
    p_pipe.add_argument("--max-posts", type=int, default=None, help="Optional extra safety cap on top of --period (default: unbounded within the window).")
    p_pipe.add_argument("--retry", default=None, metavar="BATCH_NAME", help="Skip crawling and reuse an already-crawled batch (data/raw/group_feed/groupfeed_<BATCH_NAME>.csv) from a previous run that failed after crawling -- resumes from preprocessing onward. The batch name to pass here is logged by the failed run (also printed in its error message).")
    p_pipe.add_argument("--backend", choices=["local", "api", "auto"], default="auto", help="Where infer/explain run. auto picks local if this machine looks capable (RAM/GPU), else api.")
    p_pipe.add_argument("--backend-url", default=None, help="Where the api backend's app.py is running -- either '<user>/<space-name>' on Hugging Face, or any full URL (e.g. a Colab/Kaggle Gradio share=True https://xxxx.gradio.live link). Required if --backend api, or if --backend auto falls back to api.")
    p_pipe.add_argument("--checkpoint", type=Path, default=None, help="Required if --backend local (or auto resolves to local).")
    p_pipe.add_argument("--model-name", default="vinai/phobert-base", help="Fallback only -- normally read from the checkpoint itself.")
    p_pipe.add_argument("--max-length", type=int, default=256)
    p_pipe.add_argument("--batch-size", type=int, default=16)
    p_pipe.add_argument("--explain-sample-size", type=int, default=None, help="Explain every usable comment by default (the api backend runs on GPU -- ~5s/comment including network round-trip, so a full batch is cheap). Pass a number to cap it to a random sample instead, e.g. for a very large --period on a slow --backend local machine.")
    p_pipe.add_argument("--n-steps", type=int, default=50, help="Integrated Gradients path-integral steps per head (see models/explain.py).")
    p_pipe.add_argument("--baseline", choices=["mean", "pad"], default="mean")
    p_pipe.add_argument("--seed", type=int, default=42, help="Random seed for the explain-sample draw when --explain-sample-size caps the batch.")
    _add_disable_dev_shm_arg(p_pipe)
    p_pipe.add_argument("--output-dir", type=Path, default=None, help="Where to write the dashboard (default: outputs/pipe/<group>_<timestamp>/).")
    p_pipe.set_defaults(func=cmd_pipe)

    p_cold_start = sub.add_parser(
        "cold_start",
        help="Automated pipeline stages, run with no manual steps in between: `crawl` (feed-scroll then "
        "keyword recrawl), `preprocess` (stage gold, then build the cleaned unlabeled pool), `train` "
        "(UTrustDABSA, the main joint model), or `baseline` (comparison baselines for Chapter 4).",
    )
    cold_start_sub = p_cold_start.add_subparsers(dest="cold_start_action", required=True)

    p_cold_start_crawl = cold_start_sub.add_parser(
        "crawl",
        help="Run `crawl` then `recrawl` back-to-back in one invocation. If crawl fails, recrawl is not run.",
    )
    _add_max_posts_per_group_arg(p_cold_start_crawl)
    _add_max_posts_per_query_arg(p_cold_start_crawl)
    _add_oldest_post_days_arg(p_cold_start_crawl)
    _add_disable_dev_shm_arg(p_cold_start_crawl)
    p_cold_start_crawl.set_defaults(func=cmd_cold_start_crawl)

    p_cold_start_preprocess = cold_start_sub.add_parser(
        "preprocess",
        help="Validate the local golden set (data/preprocessed/golden/), exclude rows already "
        "in it from data/raw/group_feed/, then write preprocessed/unlabeled/unlabeled.parquet "
        "(accepted rows only) plus a golden-candidate queue under preprocessed/golden/_pending/.",
    )
    p_cold_start_preprocess.set_defaults(func=cmd_cold_start_preprocess)

    p_cold_start_train = cold_start_sub.add_parser(
        "train",
        help="Train UTrustDABSA (1 PhoBERT encoder + BIO/aspect/sentiment heads, models/train.py).",
    )
    cli_args.add_model_train_args(p_cold_start_train)
    cli_args.add_loss_weight_args(p_cold_start_train)
    cli_args.add_self_training_args(p_cold_start_train)
    p_cold_start_train.set_defaults(func=cmd_cold_start_train)

    p_cold_start_evaluate = cold_start_sub.add_parser(
        "evaluate",
        help="Evaluate a trained UTrustDABSA checkpoint end-to-end on golden/test.parquet "
        "(shared_eval.py format, comparable to `baseline * evaluate`).",
    )
    p_cold_start_evaluate.add_argument("--checkpoint", type=Path, required=True)
    p_cold_start_evaluate.add_argument("--model-name", default="vinai/phobert-base", help="Fallback only -- normally read from the checkpoint itself.")
    p_cold_start_evaluate.add_argument("--max-length", type=int, default=256)
    p_cold_start_evaluate.add_argument("--batch-size", type=int, default=16)
    p_cold_start_evaluate.add_argument("--dataset", default="test", help="Which golden/<dataset>.parquet split to evaluate on (e.g. test/val/train).")
    p_cold_start_evaluate.add_argument("--max-test-examples", type=int, default=None, help="Truncate test set (smoke testing).")
    p_cold_start_evaluate.add_argument("--output-dir", type=Path, default=None, help="Where to write the result JSON (default: outputs/utrustdabsa/).")
    p_cold_start_evaluate.set_defaults(func=cmd_cold_start_evaluate)

    p_cold_start_predict = cold_start_sub.add_parser(
        "predict",
        help="Run a trained UTrustDABSA checkpoint on one pre-tokenized sentence (ad-hoc/demo).",
    )
    p_cold_start_predict.add_argument("--checkpoint", type=Path, required=True)
    p_cold_start_predict.add_argument("--model-name", default="vinai/phobert-base", help="Fallback only -- normally read from the checkpoint itself.")
    p_cold_start_predict.add_argument("--max-length", type=int, default=256)
    p_cold_start_predict.add_argument("--tokens", required=True, help="Whitespace-separated pre-tokenized words.")
    p_cold_start_predict.add_argument("--output-dir", type=Path, default=None, help="Where to write the result JSON (default: outputs/utrustdabsa/).")
    p_cold_start_predict.set_defaults(func=cmd_cold_start_predict)

    p_cold_start_explain = cold_start_sub.add_parser(
        "explain",
        help="Explain a trained UTrustDABSA checkpoint's prediction (models/explain.py: span/BIO probs + "
        "Integrated Gradients for Aspect/Sentiment) on one pre-tokenized sentence (--tokens), OR score "
        "explanation faithfulness (models/check_explain.py: comprehensiveness/sufficiency/completeness/"
        "sanity) aggregated over golden/test.parquet (--check-method). Exactly one of --tokens/--check-method "
        "is required.",
    )
    p_cold_start_explain.add_argument("--checkpoint", type=Path, required=True)
    p_cold_start_explain.add_argument("--model-name", default="vinai/phobert-base", help="Fallback only -- normally read from the checkpoint itself.")
    p_cold_start_explain.add_argument("--max-length", type=int, default=256)
    p_cold_start_explain.add_argument("--tokens", default=None, help="Whitespace-separated pre-tokenized words -- explain one sentence.")
    p_cold_start_explain.add_argument(
        "--check-method",
        choices=["comprehensiveness", "sufficiency", "completeness", "sanity", "all"],
        default=None,
        help="Run a faithfulness test over golden/test.parquet instead of explaining one sentence.",
    )
    p_cold_start_explain.add_argument("--n-steps", type=int, default=50, help="Integrated Gradients path-integral steps (per head) -- Captum's own IntegratedGradients default. Higher = more accurate (check convergence_delta in the output), roughly linear cost.")
    p_cold_start_explain.add_argument("--baseline", choices=["mean", "pad"], default="mean", help="IG baseline: mean embedding (default -- measured better completeness, especially for Sentiment) or all-pad_token_id (kept for comparison).")
    p_cold_start_explain.add_argument("--top-k", type=int, default=3, help="--check-method only: number of top-|attribution| tokens treated as the rationale for comprehensiveness/sufficiency.")
    p_cold_start_explain.add_argument("--sanity-sample-size", type=int, default=30, help="--check-method sanity/all only: how many golden/test rows to run the model-randomization sanity check on (cheaper than the full 314 -- it's a red-flag detector, not a precision aggregate).")
    p_cold_start_explain.add_argument("--batch-size", type=int, default=16, help="--check-method only: rows per batch when scanning golden/test.")
    p_cold_start_explain.add_argument("--dataset", default="test", help="--check-method only: which golden/<dataset>.parquet split to run on (e.g. test/val/train).")
    p_cold_start_explain.add_argument("--max-test-examples", type=int, default=None, help="--check-method only: truncate golden/test (smoke testing).")
    p_cold_start_explain.add_argument("--output-dir", type=Path, default=None, help="Where to write the result JSON (default: outputs/utrustdabsa/).")
    p_cold_start_explain.set_defaults(func=cmd_cold_start_explain)

    p_cold_start_baseline = cold_start_sub.add_parser(
        "baseline",
        help="Comparison baselines for Chapter 4 (SemEval-2014-style separate pipeline, "
        "nguyen2026ueh reimplementation, LLM zero-shot).",
    )
    baseline_sub = p_cold_start_baseline.add_subparsers(dest="baseline_name", required=True)

    p_semeval = baseline_sub.add_parser("semeval", help="Baseline 1: SemEval-2014-style separate ATE + classifier pipeline.")
    semeval_sub = p_semeval.add_subparsers(dest="semeval_action", required=True)
    p_semeval_ate = semeval_sub.add_parser("train-ate")
    cli_args.add_model_train_args(p_semeval_ate)
    cli_args.add_self_training_args(p_semeval_ate)
    p_semeval_ate.set_defaults(func=cmd_cold_start_baseline_semeval_train_ate)
    p_semeval_cls = semeval_sub.add_parser("train-classifier")
    cli_args.add_model_train_args(p_semeval_cls)
    cli_args.add_self_training_args(p_semeval_cls)
    p_semeval_cls.set_defaults(func=cmd_cold_start_baseline_semeval_train_classifier)
    p_semeval_eval = semeval_sub.add_parser("evaluate")
    cli_args.add_model_eval_args(p_semeval_eval)
    p_semeval_eval.set_defaults(func=cmd_cold_start_baseline_semeval_evaluate)

    p_ueh_multitask = baseline_sub.add_parser("ueh-multitask", help="UEHmultitask: nguyen2026ueh reimplementation (PhoBERT + 10 independent heads).")
    ueh_multitask_sub = p_ueh_multitask.add_subparsers(dest="ueh_multitask_action", required=True)
    p_ueh_multitask_train = ueh_multitask_sub.add_parser("train")
    cli_args.add_model_train_args(p_ueh_multitask_train)
    cli_args.add_self_training_args(p_ueh_multitask_train)
    p_ueh_multitask_train.set_defaults(func=cmd_cold_start_baseline_ueh_multitask_train)
    p_ueh_multitask_eval = ueh_multitask_sub.add_parser("evaluate")
    cli_args.add_model_eval_args(p_ueh_multitask_eval)
    p_ueh_multitask_eval.set_defaults(func=cmd_cold_start_baseline_ueh_multitask_evaluate)

    p_llm_zeroshot = baseline_sub.add_parser("llm-zeroshot", help="Baseline 3: LLM zero-shot via the Gemini API (not the model used to draft gold-expansion candidates).")
    cli_args.add_llm_zeroshot_args(p_llm_zeroshot)
    p_llm_zeroshot.add_argument("--output-dir", type=Path, default=None, help="Where to write the result JSON (default: outputs/baseline_llm_zeroshot/).")
    p_llm_zeroshot.set_defaults(func=cmd_cold_start_baseline_llm_zeroshot)

    p_expand_gold = sub.add_parser(
        "expand_gold",
        help="Human-in-the-loop gold-expansion labeling (draft with Ollama, then import after review). "
        "Not part of `cold_start` -- needs a running Ollama server and a human review step in between.",
    )
    expand_gold_sub = p_expand_gold.add_subparsers(dest="expand_gold_action", required=True)

    p_expand_gold_draft = expand_gold_sub.add_parser(
        "draft",
        help="LLM-draft labels (Ollama) for a golden-candidate queue CSV, write an Excel workbook for review.",
    )
    p_expand_gold_draft.add_argument("--queue-csv", type=Path, required=True, help="A candidates_*.csv from data/preprocessed/golden/_pending/ (written by `cold_start preprocess`).")
    p_expand_gold_draft.add_argument("--output-xlsx", type=Path, default=None, help="Default: <queue-csv stem>_review.xlsx next to the queue file.")
    p_expand_gold_draft.add_argument("--model", default="gemma4:31b-it-q4_K_M", help="Ollama model name.")
    p_expand_gold_draft.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama server base URL.")
    p_expand_gold_draft.add_argument("--timeout", type=int, default=180, help="Per-row Ollama call timeout (seconds).")
    p_expand_gold_draft.add_argument("--sleep-sec", type=float, default=0.0, help="Delay between rows (throttle).")
    p_expand_gold_draft.add_argument(
        "--num-ctx", type=int, default=8192,
        help="Ollama context window (tokens). Must fit guideline+schema+payload -- do not rely on the model's own default.",
    )
    p_expand_gold_draft.set_defaults(func=cmd_expand_gold_draft)

    p_expand_gold_import = expand_gold_sub.add_parser(
        "import",
        help="Import a human-reviewed workbook's keep_drop==KEEP rows into data/preprocessed/golden/train.parquet.",
    )
    p_expand_gold_import.add_argument("--review-xlsx", type=Path, required=True, help="The reviewed workbook (Annotate sheet).")
    p_expand_gold_import.add_argument("--candidates-csv", type=Path, required=True, help="The candidates_*.csv this workbook was drafted from.")
    p_expand_gold_import.add_argument(
        "--no-cleanup", action="store_true", default=False,
        help="Keep review-xlsx/candidates-csv after a successful import instead of deleting them (default: delete).",
    )
    p_expand_gold_import.set_defaults(func=cmd_expand_gold_import)

    return parser


################################################################################
# ENTRY POINT
################################################################################


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # cold_start/expand_gold each have nested sub-actions (crawl/preprocess/
    # train/baseline, draft/import, and baseline itself nests one level
    # deeper still -- semeval train-ate / ueh-multitask evaluate / ...)
    # -- fold all of it into the log name so runs don't share one file.
    sub_parts = [
        getattr(args, "cold_start_action", None),
        getattr(args, "baseline_name", None),
        getattr(args, "semeval_action", None),
        getattr(args, "ueh_multitask_action", None),
        getattr(args, "expand_gold_action", None),
    ]
    log_name = "_".join([args.command] + [p for p in sub_parts if p])

    log_file = log_utils.setup_logging(log_name, args.log_dir)
    logging.info("Log file: %s", log_file)

    try:
        args.func(args)
    except Exception:
        logging.exception("%s failed with an uncaught error.", log_name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
