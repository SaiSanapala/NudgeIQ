"""Database access for experiments, serving logs, attribution, and replay."""

from collections import Counter
from datetime import datetime
from typing import Any, cast

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.models.data import Interaction, Item, User
from nudgeiq.models.experiments import (
    AttributionResult,
    EventIngestionRejection,
    Experiment,
    ExperimentAnalysis,
    ExperimentAssignment,
    ExperimentStatus,
    ExperimentVariant,
    OnlineEvent,
    PromotionDecision,
    RecommendationImpression,
    RecommendationRequest,
    ReplayRun,
)


class ExperimentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def commit(self) -> None:
        await self.session.commit()

    async def rollback(self) -> None:
        await self.session.rollback()

    async def get_experiment(self, experiment_id: str) -> Experiment | None:
        return await self.session.get(Experiment, experiment_id)

    async def list_experiments(self) -> list[Experiment]:
        return list(
            (
                await self.session.scalars(
                    select(Experiment).order_by(Experiment.created_at.desc())
                )
            ).all()
        )

    async def list_active_experiments(self, at: datetime) -> list[Experiment]:
        return list(
            (
                await self.session.scalars(
                    select(Experiment)
                    .where(
                        Experiment.status == ExperimentStatus.ACTIVE,
                        or_(Experiment.start_at.is_(None), Experiment.start_at <= at),
                        or_(Experiment.end_at.is_(None), Experiment.end_at > at),
                    )
                    .order_by(Experiment.priority.desc(), Experiment.experiment_id.asc())
                )
            ).all()
        )

    async def add_experiment(
        self, experiment: Experiment, variants: list[ExperimentVariant]
    ) -> None:
        self.session.add(experiment)
        self.session.add_all(variants)
        await self.session.flush()

    async def variants(self, experiment_id: str) -> list[ExperimentVariant]:
        return list(
            (
                await self.session.scalars(
                    select(ExperimentVariant)
                    .where(ExperimentVariant.experiment_id == experiment_id)
                    .order_by(
                        ExperimentVariant.configuration["order"].as_integer(),
                        ExperimentVariant.variant_id,
                    )
                )
            ).all()
        )

    async def get_variant(self, variant_id: str) -> ExperimentVariant | None:
        return await self.session.get(ExperimentVariant, variant_id)

    async def get_assignment(self, experiment_id: str, user_id: str) -> ExperimentAssignment | None:
        return cast(
            ExperimentAssignment | None,
            await self.session.scalar(
                select(ExperimentAssignment).where(
                    ExperimentAssignment.experiment_id == experiment_id,
                    ExperimentAssignment.user_id == user_id,
                )
            ),
        )

    async def active_exclusion_assignment(
        self, exclusion_group: str, user_id: str, excluding_experiment_id: str
    ) -> ExperimentAssignment | None:
        return cast(
            ExperimentAssignment | None,
            await self.session.scalar(
                select(ExperimentAssignment)
                .join(Experiment, Experiment.experiment_id == ExperimentAssignment.experiment_id)
                .where(
                    ExperimentAssignment.user_id == user_id,
                    Experiment.exclusion_group == exclusion_group,
                    Experiment.status == ExperimentStatus.ACTIVE,
                    Experiment.experiment_id != excluding_experiment_id,
                )
                .order_by(Experiment.priority.desc(), Experiment.experiment_id.asc())
            ),
        )

    async def add_assignment(self, assignment: ExperimentAssignment) -> None:
        self.session.add(assignment)
        await self.session.flush()

    async def list_assignments(self, experiment_id: str) -> list[ExperimentAssignment]:
        return list(
            (
                await self.session.scalars(
                    select(ExperimentAssignment)
                    .where(ExperimentAssignment.experiment_id == experiment_id)
                    .order_by(ExperimentAssignment.assigned_at, ExperimentAssignment.user_id)
                )
            ).all()
        )

    async def user_facts(self, user_id: str) -> dict[str, object] | None:
        user = await self.session.get(User, user_id)
        if user is None:
            return None
        return {
            "user_id": user.user_id,
            "history_count": user.total_interactions,
            **user.metadata_json,
        }

    async def get_request_by_idempotency(self, key: str) -> RecommendationRequest | None:
        return cast(
            RecommendationRequest | None,
            await self.session.scalar(
                select(RecommendationRequest).where(RecommendationRequest.idempotency_key == key)
            ),
        )

    async def get_request(self, request_id: str) -> RecommendationRequest | None:
        return await self.session.get(RecommendationRequest, request_id)

    async def add_serving_records(
        self,
        request: RecommendationRequest,
        impressions: list[RecommendationImpression],
        decision: PromotionDecision | None,
    ) -> None:
        self.session.add(request)
        # The models intentionally avoid a large ORM relationship graph. Establish the
        # parent row first while retaining one short, atomic transaction.
        await self.session.flush()
        self.session.add_all(impressions)
        if decision is not None:
            self.session.add(decision)
        await self.session.flush()

    async def impressions_for_request(self, request_id: str) -> list[RecommendationImpression]:
        return list(
            (
                await self.session.scalars(
                    select(RecommendationImpression)
                    .where(RecommendationImpression.recommendation_request_id == request_id)
                    .order_by(RecommendationImpression.rank)
                )
            ).all()
        )

    async def get_event(self, event_id: str) -> OnlineEvent | None:
        return await self.session.get(OnlineEvent, event_id)

    async def add_event(self, event: OnlineEvent) -> None:
        self.session.add(event)
        await self.session.flush()

    async def add_rejection(self, rejection: EventIngestionRejection) -> None:
        self.session.add(rejection)
        await self.session.flush()

    async def qualifying_impression(
        self,
        *,
        user_id: str,
        item_id: str,
        before: datetime,
        after: datetime,
        session_id: str | None,
    ) -> RecommendationImpression | None:
        statement = (
            select(RecommendationImpression)
            .join(
                RecommendationRequest,
                RecommendationRequest.recommendation_request_id
                == RecommendationImpression.recommendation_request_id,
            )
            .where(
                RecommendationImpression.user_id == user_id,
                RecommendationImpression.item_id == item_id,
                RecommendationImpression.displayed_at < before,
                RecommendationImpression.displayed_at >= after,
            )
            .order_by(
                RecommendationImpression.displayed_at.desc(),
                RecommendationImpression.impression_id.desc(),
            )
        )
        if session_id is not None:
            statement = statement.where(
                or_(
                    RecommendationRequest.context["session_id"].as_string() == session_id,
                    RecommendationRequest.context["session_id"].is_(None),
                )
            )
        return cast(RecommendationImpression | None, await self.session.scalar(statement.limit(1)))

    async def promotion_for_request(self, request_id: str) -> PromotionDecision | None:
        return cast(
            PromotionDecision | None,
            await self.session.scalar(
                select(PromotionDecision).where(
                    PromotionDecision.recommendation_request_id == request_id
                )
            ),
        )

    async def add_attribution(self, attribution: AttributionResult) -> None:
        self.session.add(attribution)
        await self.session.flush()

    async def get_attribution(
        self, event_id: str, attribution_type: str
    ) -> AttributionResult | None:
        return cast(
            AttributionResult | None,
            await self.session.scalar(
                select(AttributionResult).where(
                    AttributionResult.event_id == event_id,
                    AttributionResult.attribution_type == attribution_type,
                )
            ),
        )

    async def experiment_analysis_rows(self, experiment_id: str) -> list[dict[str, object]]:
        assignments = await self.list_assignments(experiment_id)
        requests = list(
            (
                await self.session.scalars(
                    select(RecommendationRequest).where(
                        RecommendationRequest.experiment_id == experiment_id
                    )
                )
            ).all()
        )
        request_ids = [item.recommendation_request_id for item in requests]
        impressions = (
            list(
                (
                    await self.session.scalars(
                        select(RecommendationImpression).where(
                            RecommendationImpression.recommendation_request_id.in_(request_ids)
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
                    select(OnlineEvent).where(OnlineEvent.experiment_id == experiment_id)
                )
            ).all()
        )
        decisions = (
            list(
                (
                    await self.session.scalars(
                        select(PromotionDecision).where(
                            PromotionDecision.recommendation_request_id.in_(request_ids)
                        )
                    )
                ).all()
            )
            if request_ids
            else []
        )
        requests_by_assignment: dict[str, list[RecommendationRequest]] = {}
        for request in requests:
            if request.assignment_id:
                requests_by_assignment.setdefault(request.assignment_id, []).append(request)
        impressions_by_request: dict[str, list[RecommendationImpression]] = {}
        for impression in impressions:
            impressions_by_request.setdefault(impression.recommendation_request_id, []).append(
                impression
            )
        events_by_unit: dict[tuple[str, str], list[OnlineEvent]] = {}
        for event in events:
            if event.variant_id:
                events_by_unit.setdefault((event.variant_id, event.user_id), []).append(event)
        decisions_by_request: dict[str, list[PromotionDecision]] = {}
        for decision in decisions:
            decisions_by_request.setdefault(decision.recommendation_request_id, []).append(decision)
        output: list[dict[str, object]] = []
        for assignment in assignments:
            unit_requests = requests_by_assignment.get(assignment.assignment_id, [])
            unit_impressions = [
                impression
                for request in unit_requests
                for impression in impressions_by_request.get(request.recommendation_request_id, [])
            ]
            unit_events = events_by_unit.get((assignment.variant_id, assignment.user_id), [])
            unit_decisions = [
                decision
                for request in unit_requests
                for decision in decisions_by_request.get(request.recommendation_request_id, [])
            ]
            output.append(
                {
                    "variant_id": assignment.variant_id,
                    "user_id": assignment.user_id,
                    "exposed": bool(unit_impressions),
                    "requests": len(unit_requests),
                    "impressions": len(unit_impressions),
                    "click": any(item.event_type == "click" for item in unit_events),
                    "cart": any(item.event_type == "add_to_cart" for item in unit_events),
                    "purchase": any(item.event_type == "purchase" for item in unit_events),
                    "promotion_offered": any(item.offered for item in unit_decisions),
                    "promotion_redeemed": any(
                        item.event_type == "promotion_redemption" for item in unit_events
                    ),
                    "revenue": sum(
                        float(item.revenue or 0)
                        for item in unit_events
                        if item.event_type == "purchase"
                    ),
                }
            )
        return output

    async def operational_metrics(self, experiment_id: str) -> dict[str, Any]:
        requests = list(
            (
                await self.session.scalars(
                    select(RecommendationRequest).where(
                        RecommendationRequest.experiment_id == experiment_id
                    )
                )
            ).all()
        )
        request_ids = [item.recommendation_request_id for item in requests]
        impressions = (
            list(
                (
                    await self.session.scalars(
                        select(RecommendationImpression).where(
                            RecommendationImpression.recommendation_request_id.in_(request_ids)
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
                    select(OnlineEvent).where(OnlineEvent.experiment_id == experiment_id)
                )
            ).all()
        )
        decisions = (
            list(
                (
                    await self.session.scalars(
                        select(PromotionDecision).where(
                            PromotionDecision.recommendation_request_id.in_(request_ids)
                        )
                    )
                ).all()
            )
            if request_ids
            else []
        )
        event_ids = [item.event_id for item in events]
        attributions = (
            list(
                (
                    await self.session.scalars(
                        select(AttributionResult).where(AttributionResult.event_id.in_(event_ids))
                    )
                ).all()
            )
            if event_ids
            else []
        )
        active_catalog = len(
            (await self.session.scalars(select(Item.item_id).where(Item.active.is_(True)))).all()
        )
        counts = Counter(item.item_id for item in impressions)
        impression_lookup = {
            (item.recommendation_request_id, item.item_id): item.rank for item in impressions
        }
        click_ranks = [
            impression_lookup[(item.recommendation_request_id, item.item_id)]
            for item in events
            if item.event_type == "click"
            and item.recommendation_request_id
            and item.item_id
            and (item.recommendation_request_id, item.item_id) in impression_lookup
        ]
        purchase_ranks = [
            impression_lookup[(item.recommendation_request_id, item.item_id)]
            for item in events
            if item.event_type == "purchase"
            and item.recommendation_request_id
            and item.item_id
            and (item.recommendation_request_id, item.item_id) in impression_lookup
        ]
        latencies = sorted(item.latency_ms for item in requests)

        def percentile(fraction: float) -> float | None:
            if not latencies:
                return None
            return latencies[min(len(latencies) - 1, round((len(latencies) - 1) * fraction))]

        attributed_revenue = sum(float(item.revenue) for item in attributions)
        promotion_cost = sum(float(item.promotion_cost) for item in attributions)
        purchases = [item for item in events if item.event_type == "purchase"]
        return {
            "recommendation_requests": len(requests),
            "impressions": len(impressions),
            "clicks": sum(item.event_type == "click" for item in events),
            "carts": sum(item.event_type == "add_to_cart" for item in events),
            "purchases": len(purchases),
            "promotions_offered": sum(item.offered for item in decisions),
            "promotions_redeemed": sum(
                item.event_type == "promotion_redemption" for item in events
            ),
            "revenue": attributed_revenue,
            "average_order_value": attributed_revenue / len(purchases) if purchases else 0.0,
            "promotion_cost": promotion_cost,
            "net_revenue": attributed_revenue - promotion_cost,
            "estimated_incremental_profit": sum(
                float(item.expected_incremental_profit or 0) for item in decisions if item.offered
            ),
            "average_clicked_rank": sum(click_ranks) / len(click_ranks) if click_ranks else None,
            "average_purchased_rank": (
                sum(purchase_ranks) / len(purchase_ranks) if purchase_ranks else None
            ),
            "recommendation_coverage": len(counts) / active_catalog if active_catalog else 0.0,
            "item_concentration": max(counts.values(), default=0) / max(1, len(impressions)),
            "fallback_rate": sum(item.fallback_reason is not None for item in requests)
            / max(1, len(requests)),
            "empty_recommendation_rate": sum(
                not any(
                    impression.recommendation_request_id == request.recommendation_request_id
                    for impression in impressions
                )
                for request in requests
            )
            / max(1, len(requests)),
            "api_error_rate": sum(item.status != "completed" for item in requests)
            / max(1, len(requests)),
            "cache_hit_rate": sum(item.cache_status == "hit" for item in requests)
            / max(1, len(requests)),
            "latency_ms": {
                "p50": percentile(0.50),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
            },
            "artifact_load_failures": 0,
            "long_tail_exposure": {
                "status": "unavailable",
                "reason": "online item popularity bands are not persisted in Milestone 7 logs",
            },
        }

    async def add_analysis(self, analysis: ExperimentAnalysis) -> None:
        self.session.add(analysis)
        await self.session.flush()

    async def analyses(self, experiment_id: str) -> list[ExperimentAnalysis]:
        return list(
            (
                await self.session.scalars(
                    select(ExperimentAnalysis)
                    .where(ExperimentAnalysis.experiment_id == experiment_id)
                    .order_by(ExperimentAnalysis.created_at.desc())
                )
            ).all()
        )

    async def add_replay(self, run: ReplayRun) -> None:
        self.session.add(run)
        await self.session.flush()

    async def get_replay(self, replay_run_id: str) -> ReplayRun | None:
        return await self.session.get(ReplayRun, replay_run_id)

    async def list_replays(self) -> list[ReplayRun]:
        return list(
            (
                await self.session.scalars(select(ReplayRun).order_by(ReplayRun.created_at.desc()))
            ).all()
        )

    async def source_events(
        self,
        dataset_version_id: str,
        start: datetime | None,
        end: datetime | None,
        after_timestamp: datetime | None,
        after_event_id: str | None,
    ) -> list[Interaction]:
        statement = select(Interaction).where(Interaction.dataset_version_id == dataset_version_id)
        if start:
            statement = statement.where(Interaction.event_timestamp >= start)
        if end:
            statement = statement.where(Interaction.event_timestamp <= end)
        if after_timestamp:
            statement = statement.where(
                or_(
                    Interaction.event_timestamp > after_timestamp,
                    and_(
                        Interaction.event_timestamp == after_timestamp,
                        Interaction.event_id > (after_event_id or ""),
                    ),
                )
            )
        return list(
            (
                await self.session.scalars(
                    statement.order_by(Interaction.event_timestamp, Interaction.event_id)
                )
            ).all()
        )
