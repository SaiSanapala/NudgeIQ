"""Bounded SQL access for monitoring and operational metadata."""

from datetime import datetime
from typing import Any, cast

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.models.data import Interaction, SplitAssignment, SplitName
from nudgeiq.models.experiments import (
    AttributionResult,
    EventIngestionRejection,
    Experiment,
    ExperimentAssignment,
    ExperimentVariant,
    OnlineEvent,
    PromotionDecision,
    RecommendationImpression,
    RecommendationRequest,
    ReplayRun,
)
from nudgeiq.models.operations import (
    Alert,
    DriftReferenceProfile,
    FeatureSnapshot,
    ModelPromotionDecision,
    MonitoringMetric,
    MonitoringRun,
    PipelineRun,
    RecommendationCandidate,
    ShadowDeployment,
    ShadowRun,
)
from nudgeiq.models.recommendation import RetrievalConfiguration


class MonitoringRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_run(self, identifier: str) -> MonitoringRun | None:
        return await self.session.get(MonitoringRun, identifier)

    async def list_runs(self) -> list[MonitoringRun]:
        return list(
            (
                await self.session.scalars(
                    select(MonitoringRun).order_by(MonitoringRun.created_at.desc())
                )
            ).all()
        )

    async def add_run(self, run: MonitoringRun, metrics: list[MonitoringMetric]) -> None:
        self.session.add(run)
        self.session.add_all(metrics)
        await self.session.flush()

    async def metrics_for_run(self, identifier: str) -> list[MonitoringMetric]:
        return list(
            (
                await self.session.scalars(
                    select(MonitoringMetric)
                    .where(MonitoringMetric.monitoring_run_id == identifier)
                    .order_by(MonitoringMetric.metric_name, MonitoringMetric.segment)
                )
            ).all()
        )

    async def current_alert(self, key: str) -> Alert | None:
        return cast(
            Alert | None,
            await self.session.scalar(
                select(Alert).where(
                    Alert.deduplication_key == key,
                    Alert.status.in_(("open", "acknowledged", "suppressed")),
                )
            ),
        )

    async def add_alert(self, alert: Alert) -> None:
        self.session.add(alert)
        await self.session.flush()

    async def list_alerts(self) -> list[Alert]:
        return list(
            (
                await self.session.scalars(select(Alert).order_by(Alert.last_detected_at.desc()))
            ).all()
        )

    async def get_alert(self, identifier: str) -> Alert | None:
        return await self.session.get(Alert, identifier)

    async def add_feature_snapshot(self, snapshot: FeatureSnapshot) -> None:
        self.session.add(snapshot)
        await self.session.flush()

    async def feature_snapshots(
        self, model_version_id: str, start: datetime, end: datetime
    ) -> list[FeatureSnapshot]:
        return list(
            (
                await self.session.scalars(
                    select(FeatureSnapshot)
                    .where(
                        FeatureSnapshot.model_version_id == model_version_id,
                        FeatureSnapshot.captured_at >= start,
                        FeatureSnapshot.captured_at < end,
                    )
                    .order_by(FeatureSnapshot.captured_at, FeatureSnapshot.feature_snapshot_id)
                )
            ).all()
        )

    async def window_counts(
        self, start: datetime, end: datetime, subject: dict[str, str | None] | None = None
    ) -> dict[str, Any]:
        subject = subject or {}
        event_filter: list[Any] = [
            OnlineEvent.event_timestamp >= start,
            OnlineEvent.event_timestamp < end,
        ]
        request_filter: list[Any] = [
            RecommendationRequest.created_at >= start,
            RecommendationRequest.created_at < end,
        ]
        promotion_filter: list[Any] = [
            PromotionDecision.decided_at >= start,
            PromotionDecision.decided_at < end,
        ]
        if subject.get("experiment_id"):
            event_filter.append(OnlineEvent.experiment_id == subject["experiment_id"])
            request_filter.append(RecommendationRequest.experiment_id == subject["experiment_id"])
            promotion_filter.append(PromotionDecision.experiment_id == subject["experiment_id"])
        if subject.get("replay_run_id"):
            event_filter.append(OnlineEvent.replay_run_id == subject["replay_run_id"])
            request_filter.append(
                RecommendationRequest.context["replay_run_id"].as_string()
                == subject["replay_run_id"]
            )
        if subject.get("model_version_id"):
            request_filter.append(
                RecommendationRequest.ranking_model_version_id == subject["model_version_id"]
            )
        if subject.get("policy_version_id"):
            promotion_filter.append(
                PromotionDecision.targeting_policy_version_id == subject["policy_version_id"]
            )
        event_count = int(
            await self.session.scalar(
                select(func.count()).select_from(OnlineEvent).where(*event_filter)
            )
            or 0
        )
        rejection_count = int(
            await self.session.scalar(
                select(func.count())
                .select_from(EventIngestionRejection)
                .where(
                    EventIngestionRejection.rejected_at >= start,
                    EventIngestionRejection.rejected_at < end,
                )
            )
            or 0
        )
        request_count = int(
            await self.session.scalar(
                select(func.count()).select_from(RecommendationRequest).where(*request_filter)
            )
            or 0
        )
        requests = list(
            (
                await self.session.scalars(
                    select(RecommendationRequest)
                    .where(*request_filter)
                    .order_by(RecommendationRequest.created_at)
                )
            ).all()
        )
        impressions = list(
            (
                await self.session.scalars(
                    select(RecommendationImpression)
                    .join(RecommendationRequest)
                    .where(*request_filter)
                )
            ).all()
        )
        request_ids = [item.recommendation_request_id for item in requests]
        candidates = (
            list(
                (
                    await self.session.scalars(
                        select(RecommendationCandidate)
                        .where(RecommendationCandidate.recommendation_request_id.in_(request_ids))
                        .order_by(
                            RecommendationCandidate.recommendation_request_id,
                            RecommendationCandidate.candidate_rank,
                        )
                    )
                ).all()
            )
            if request_ids
            else []
        )
        events = list(
            (
                await self.session.scalars(
                    select(OnlineEvent)
                    .where(*event_filter)
                    .order_by(OnlineEvent.event_timestamp, OnlineEvent.event_id)
                )
            ).all()
        )
        events_ingestion_order = list(
            (
                await self.session.scalars(
                    select(OnlineEvent)
                    .where(*event_filter)
                    .order_by(OnlineEvent.ingested_at, OnlineEvent.event_id)
                )
            ).all()
        )
        rejections = list(
            (
                await self.session.scalars(
                    select(EventIngestionRejection).where(
                        EventIngestionRejection.rejected_at >= start,
                        EventIngestionRejection.rejected_at < end,
                    )
                )
            ).all()
        )
        promotions = list(
            (await self.session.scalars(select(PromotionDecision).where(*promotion_filter))).all()
        )
        assignments = list(
            (
                await self.session.scalars(
                    select(ExperimentAssignment).where(
                        ExperimentAssignment.assigned_at >= start,
                        ExperimentAssignment.assigned_at < end,
                        *(
                            [ExperimentAssignment.experiment_id == subject["experiment_id"]]
                            if subject.get("experiment_id")
                            else []
                        ),
                    )
                )
            ).all()
        )
        experiment = (
            await self.session.get(Experiment, subject["experiment_id"])
            if subject.get("experiment_id")
            else None
        )
        variants = (
            list(
                (
                    await self.session.scalars(
                        select(ExperimentVariant).where(
                            ExperimentVariant.experiment_id == subject["experiment_id"]
                        )
                    )
                ).all()
            )
            if subject.get("experiment_id")
            else []
        )
        attributions = list(
            (
                await self.session.scalars(
                    select(AttributionResult).where(
                        AttributionResult.attributed_at >= start,
                        AttributionResult.attributed_at < end,
                        *(
                            [AttributionResult.experiment_id == subject["experiment_id"]]
                            if subject.get("experiment_id")
                            else []
                        ),
                    )
                )
            ).all()
        )
        retrieval_ids = {
            item.retrieval_configuration_id for item in requests if item.retrieval_configuration_id
        }
        popularity_profiles: dict[str, dict[str, Any]] = {}
        for retrieval_id in sorted(retrieval_ids):
            retrieval = await self.session.get(RetrievalConfiguration, retrieval_id)
            if not retrieval:
                continue
            count_rows = (
                await self.session.execute(
                    select(Interaction.item_id, func.count())
                    .join(
                        SplitAssignment,
                        (SplitAssignment.event_id == Interaction.event_id)
                        & (SplitAssignment.dataset_version_id == Interaction.dataset_version_id),
                    )
                    .where(
                        Interaction.dataset_version_id == retrieval.dataset_version_id,
                        SplitAssignment.split_name == SplitName.TRAIN,
                        Interaction.item_id.is_not(None),
                    )
                    .group_by(Interaction.item_id)
                )
            ).all()
            counts: dict[str, int] = {
                str(item_id): int(count) for item_id, count in count_rows if item_id is not None
            }
            popularity_profiles[retrieval_id] = {
                "profile_version": f"train-popularity:{retrieval.dataset_version_id}",
                "dataset_version_id": retrieval.dataset_version_id,
                "training_counts": counts,
            }
        attribution_count = int(
            await self.session.scalar(
                select(func.count())
                .select_from(AttributionResult)
                .where(
                    AttributionResult.attributed_at >= start, AttributionResult.attributed_at < end
                )
            )
            or 0
        )
        replay = (
            await self.session.get(ReplayRun, subject["replay_run_id"])
            if subject.get("replay_run_id")
            else None
        )
        return {
            "event_count": event_count,
            "rejection_count": rejection_count,
            "request_count": request_count,
            "requests": requests,
            "impressions": impressions,
            "candidates": candidates,
            "events": events,
            "events_ingestion_order": events_ingestion_order,
            "rejections": rejections,
            "promotions": promotions,
            "attribution_count": attribution_count,
            "attributions": attributions,
            "assignments": assignments,
            "experiment": experiment,
            "variants": variants,
            "popularity_profiles": popularity_profiles,
            "replay": replay,
        }

    async def get_replay(self, identifier: str) -> ReplayRun | None:
        return await self.session.get(ReplayRun, identifier)

    async def add_pipeline_run(self, run: PipelineRun) -> None:
        self.session.add(run)
        await self.session.flush()

    async def list_pipeline_runs(self) -> list[PipelineRun]:
        return list(
            (
                await self.session.scalars(
                    select(PipelineRun).order_by(PipelineRun.created_at.desc())
                )
            ).all()
        )

    async def get_pipeline_run(self, identifier: str) -> PipelineRun | None:
        return await self.session.get(PipelineRun, identifier)

    async def add_promotion(self, decision: ModelPromotionDecision) -> None:
        self.session.add(decision)
        await self.session.flush()

    async def list_promotions(self) -> list[ModelPromotionDecision]:
        return list(
            (
                await self.session.scalars(
                    select(ModelPromotionDecision).order_by(
                        ModelPromotionDecision.created_at.desc()
                    )
                )
            ).all()
        )

    async def get_promotion(self, identifier: str) -> ModelPromotionDecision | None:
        return await self.session.get(ModelPromotionDecision, identifier)

    async def add_shadow(self, run: ShadowRun) -> None:
        self.session.add(run)
        await self.session.flush()

    async def list_shadows(self) -> list[ShadowRun]:
        return list(
            (
                await self.session.scalars(
                    select(ShadowRun).order_by(ShadowRun.generated_at.desc())
                )
            ).all()
        )

    async def shadows_for_deployment(self, identifier: str) -> list[ShadowRun]:
        return list(
            (
                await self.session.scalars(
                    select(ShadowRun)
                    .where(ShadowRun.shadow_deployment_id == identifier)
                    .order_by(ShadowRun.generated_at.desc())
                )
            ).all()
        )

    async def eligible_shadow_request_count(self, deployment: ShadowDeployment) -> int:
        conditions: list[Any] = [
            RecommendationRequest.retrieval_configuration_id
            == deployment.active_retrieval_configuration_id,
            RecommendationRequest.created_at >= (deployment.start_at or deployment.created_at),
        ]
        if deployment.end_at:
            conditions.append(RecommendationRequest.created_at < deployment.end_at)
        return int(
            await self.session.scalar(
                select(func.count()).select_from(RecommendationRequest).where(*conditions)
            )
            or 0
        )

    async def get_shadow(self, identifier: str) -> ShadowRun | None:
        return await self.session.get(ShadowRun, identifier)

    async def add_shadow_deployment(self, deployment: ShadowDeployment) -> None:
        self.session.add(deployment)
        await self.session.flush()

    async def get_shadow_deployment(self, identifier: str) -> ShadowDeployment | None:
        return await self.session.get(ShadowDeployment, identifier)

    async def list_shadow_deployments(self) -> list[ShadowDeployment]:
        return list(
            (
                await self.session.scalars(
                    select(ShadowDeployment).order_by(ShadowDeployment.created_at.desc())
                )
            ).all()
        )

    async def active_shadow_deployment(
        self, active_retrieval_configuration_id: str, at: datetime
    ) -> ShadowDeployment | None:
        return cast(
            ShadowDeployment | None,
            await self.session.scalar(
                select(ShadowDeployment)
                .where(
                    ShadowDeployment.status == "active",
                    ShadowDeployment.enabled.is_(True),
                    ShadowDeployment.active_retrieval_configuration_id
                    == active_retrieval_configuration_id,
                    (ShadowDeployment.start_at.is_(None) | (ShadowDeployment.start_at <= at)),
                    (ShadowDeployment.end_at.is_(None) | (ShadowDeployment.end_at > at)),
                )
                .order_by(ShadowDeployment.created_at.desc())
            ),
        )

    async def add_reference_profile(self, profile: DriftReferenceProfile) -> None:
        self.session.add(profile)
        await self.session.flush()

    async def get_reference_profile(self, identifier: str) -> DriftReferenceProfile | None:
        return await self.session.get(DriftReferenceProfile, identifier)

    async def list_reference_profiles(
        self, model_version_id: str | None = None
    ) -> list[DriftReferenceProfile]:
        statement = select(DriftReferenceProfile)
        if model_version_id:
            statement = statement.where(DriftReferenceProfile.model_version_id == model_version_id)
        return list(
            (
                await self.session.scalars(
                    statement.order_by(DriftReferenceProfile.created_at.desc())
                )
            ).all()
        )

    async def active_reference_profile(self, model_version_id: str) -> DriftReferenceProfile | None:
        return cast(
            DriftReferenceProfile | None,
            await self.session.scalar(
                select(DriftReferenceProfile).where(
                    DriftReferenceProfile.model_version_id == model_version_id,
                    DriftReferenceProfile.status == "active",
                )
            ),
        )

    async def commit(self) -> None:
        await self.session.commit()

    async def rollback(self) -> None:
        await self.session.rollback()
