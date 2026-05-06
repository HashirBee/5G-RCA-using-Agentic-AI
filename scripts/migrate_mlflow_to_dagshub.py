from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlparse

from mlflow.entities import Metric, Param, RunStatus, ViewType
from mlflow.tracking import MlflowClient


DEFAULT_DAGSHUB_URI = "https://dagshub.com/HashirBee/5G-RCA-using-Agentic-AI.mlflow"


@dataclass(slots=True)
class MigrationStats:
    experiments_seen: int = 0
    experiments_created: int = 0
    runs_seen: int = 0
    runs_migrated: int = 0
    runs_skipped: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migrate local MLflow runs (mlruns/) to a remote tracking server (e.g. DagsHub)."
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root containing local mlruns directory.",
    )
    parser.add_argument(
        "--source-uri",
        default=None,
        help="Source tracking URI. Defaults to file://<project_root>/mlruns.",
    )
    parser.add_argument(
        "--dest-uri",
        default=DEFAULT_DAGSHUB_URI,
        help="Destination tracking URI (DagsHub MLflow endpoint).",
    )
    parser.add_argument(
        "--username",
        default=None,
        help="Destination username; falls back to MLFLOW_TRACKING_USERNAME.",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="Destination password/token; falls back to MLFLOW_TRACKING_PASSWORD.",
    )
    parser.add_argument(
        "--experiment-name",
        action="append",
        default=[],
        help="Optional experiment name filter. Can be provided multiple times.",
    )
    parser.add_argument(
        "--include-deleted",
        action="store_true",
        help="Include deleted runs in source scan.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt.",
    )
    return parser.parse_args()


def _artifact_root_from_uri(artifact_uri: str) -> Path:
    parsed = urlparse(artifact_uri)
    if parsed.scheme != "file":
        raise ValueError(f"Only file:// artifact URIs are supported for source migration. Got: {artifact_uri}")
    return Path(unquote(parsed.path.lstrip("/")))


def _ensure_destination_auth(username: str | None, password: str | None) -> None:
    resolved_username = username or os.getenv("MLFLOW_TRACKING_USERNAME")
    resolved_password = password or os.getenv("MLFLOW_TRACKING_PASSWORD")
    if not resolved_username or not resolved_password:
        raise RuntimeError(
            "Missing destination MLflow credentials. Set MLFLOW_TRACKING_USERNAME and "
            "MLFLOW_TRACKING_PASSWORD, or pass --username and --password."
        )
    os.environ["MLFLOW_TRACKING_USERNAME"] = resolved_username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = resolved_password


def _collect_source_experiments(
    source_client: MlflowClient,
    allowed_experiment_names: set[str],
) -> list:
    experiments = source_client.search_experiments(view_type=ViewType.ALL)
    if not allowed_experiment_names:
        return experiments
    return [exp for exp in experiments if exp.name in allowed_experiment_names]


def _collect_source_runs(source_client: MlflowClient, experiment_id: str, include_deleted: bool) -> list:
    view_type = ViewType.ALL if include_deleted else ViewType.ACTIVE_ONLY
    return source_client.search_runs(
        experiment_ids=[experiment_id],
        run_view_type=view_type,
        max_results=50000,
        order_by=["attributes.start_time ASC"],
    )


def _build_destination_experiment_map(dest_client: MlflowClient) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for exp in dest_client.search_experiments(view_type=ViewType.ALL):
        mapping[exp.name] = exp.experiment_id
    return mapping


def _build_already_migrated_set(dest_client: MlflowClient, dest_experiment_id: str) -> set[str]:
    migrated: set[str] = set()
    runs = dest_client.search_runs(
        experiment_ids=[dest_experiment_id],
        run_view_type=ViewType.ALL,
        max_results=50000,
    )
    for run in runs:
        source_id = run.data.tags.get("migration.source_run_id")
        if source_id:
            migrated.add(source_id)
    return migrated


def _copy_artifacts(
    *,
    source_artifact_root: Path,
    dest_client: MlflowClient,
    dest_run_id: str,
) -> None:
    if not source_artifact_root.exists():
        return
    with TemporaryDirectory(prefix="mlflow_migrate_artifacts_") as temp_dir:
        temp_root = Path(temp_dir)
        for artifact_file in source_artifact_root.rglob("*"):
            if not artifact_file.is_file():
                continue
            relative = artifact_file.relative_to(source_artifact_root)
            local_copy = temp_root / relative
            local_copy.parent.mkdir(parents=True, exist_ok=True)
            local_copy.write_bytes(artifact_file.read_bytes())
            artifact_path = str(relative.parent).replace("\\", "/")
            if artifact_path == ".":
                artifact_path = None
            dest_client.log_artifact(dest_run_id, str(local_copy), artifact_path=artifact_path)


def _normalize_run_status(status: object) -> str:
    if status is None:
        return "FINISHED"
    if isinstance(status, int):
        return RunStatus.to_string(status)
    status_str = str(status).strip()
    if status_str.isdigit():
        return RunStatus.to_string(int(status_str))
    return status_str


def migrate(args: argparse.Namespace) -> MigrationStats:
    project_root = Path(args.project_root).resolve()
    source_uri = args.source_uri or (project_root / "mlruns").resolve().as_uri()
    destination_uri = args.dest_uri
    allowed_experiment_names = set(args.experiment_name)

    _ensure_destination_auth(args.username, args.password)

    source_client = MlflowClient(tracking_uri=source_uri)
    dest_client = MlflowClient(tracking_uri=destination_uri)
    dest_exp_map = _build_destination_experiment_map(dest_client)
    stats = MigrationStats()

    source_experiments = _collect_source_experiments(source_client, allowed_experiment_names)
    stats.experiments_seen = len(source_experiments)

    for source_exp in source_experiments:
        if source_exp.name in {"Default"} and source_exp.experiment_id == "0":
            # Keep default experiment if it contains runs; no special skip logic required.
            pass

        dest_experiment_id = dest_exp_map.get(source_exp.name)
        if dest_experiment_id is None:
            dest_experiment_id = dest_client.create_experiment(
                name=source_exp.name,
                artifact_location=None,
                tags={
                    "migration.source_experiment_id": source_exp.experiment_id,
                },
            )
            dest_exp_map[source_exp.name] = dest_experiment_id
            stats.experiments_created += 1

        source_runs = _collect_source_runs(source_client, source_exp.experiment_id, args.include_deleted)
        already_migrated_source_ids = _build_already_migrated_set(dest_client, dest_experiment_id)
        run_id_map: dict[str, str] = {}

        for source_run in source_runs:
            stats.runs_seen += 1
            source_run_id = source_run.info.run_id
            if source_run_id in already_migrated_source_ids:
                stats.runs_skipped += 1
                continue

            tags = dict(source_run.data.tags)
            old_parent = tags.get("mlflow.parentRunId")
            if old_parent and old_parent in run_id_map:
                tags["mlflow.parentRunId"] = run_id_map[old_parent]
            tags["migration.source_run_id"] = source_run_id
            tags["migration.source_experiment_id"] = source_exp.experiment_id

            created_run = dest_client.create_run(
                experiment_id=dest_experiment_id,
                start_time=source_run.info.start_time,
                tags=tags,
            )
            dest_run_id = created_run.info.run_id
            run_id_map[source_run_id] = dest_run_id

            params = [Param(key=k, value=str(v)) for k, v in source_run.data.params.items()]
            metric_entities: list[Metric] = []
            for metric_key in source_run.data.metrics:
                for metric_entry in source_client.get_metric_history(source_run_id, metric_key):
                    metric_entities.append(
                        Metric(
                            key=metric_entry.key,
                            value=float(metric_entry.value),
                            timestamp=int(metric_entry.timestamp),
                            step=int(metric_entry.step),
                        )
                    )

            # Batched logging helps large runs.
            batch_size = 500
            for start in range(0, max(len(params), len(metric_entities), 1), batch_size):
                dest_client.log_batch(
                    run_id=dest_run_id,
                    metrics=metric_entities[start : start + batch_size],
                    params=params[start : start + batch_size],
                    tags=[],
                )

            source_artifact_root = _artifact_root_from_uri(source_run.info.artifact_uri)
            _copy_artifacts(
                source_artifact_root=source_artifact_root,
                dest_client=dest_client,
                dest_run_id=dest_run_id,
            )

            status = _normalize_run_status(source_run.info.status)
            end_time = source_run.info.end_time or source_run.info.start_time
            dest_client.set_terminated(
                run_id=dest_run_id,
                status=status,
                end_time=end_time,
            )
            stats.runs_migrated += 1

    return stats


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    source_uri = args.source_uri or (project_root / "mlruns").resolve().as_uri()
    print(f"Source tracking URI: {source_uri}")
    print(f"Destination tracking URI: {args.dest_uri}")
    if args.experiment_name:
        print(f"Experiment filter: {', '.join(args.experiment_name)}")
    if not args.yes:
        confirmation = input("Proceed with migration? [y/N]: ").strip().lower()
        if confirmation not in {"y", "yes"}:
            print("Cancelled.")
            return

    stats = migrate(args)
    print(
        "Done. "
        f"experiments_seen={stats.experiments_seen}, "
        f"experiments_created={stats.experiments_created}, "
        f"runs_seen={stats.runs_seen}, "
        f"runs_migrated={stats.runs_migrated}, "
        f"runs_skipped={stats.runs_skipped}"
    )


if __name__ == "__main__":
    main()
