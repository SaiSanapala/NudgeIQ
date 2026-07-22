"""PostgreSQL-backed, split-safe inputs and metadata for recommenders."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.models.data import Interaction, Item, SplitAssignment, SplitName
from nudgeiq.models.recommendation import (
    AnalysisRun,
    EvaluationResult,
    ModelVersion,
    RankingDatasetVersion,
    RetrievalConfiguration,
    TrainingStatus,
)
from nudgeiq.models.uplift import TargetingPolicyVersion, UpliftDatasetVersion
from nudgeiq.recommendation.schemas import TrainingEvent


@dataclass(frozen=True)
class PersistedSplitData:
    """Events and catalog facts loaded from one persisted dataset split."""

    dataset_version_id: str
    split_name: SplitName
    events: list[TrainingEvent]
    active_items: set[str]
    minimum_timestamp: datetime
    maximum_timestamp: datetime
    split_configuration: dict[str, Any]

    @property
    def user_count(self) -> int:
        return len({event.user_id for event in self.events})

    @property
    def item_count(self) -> int:
        return len({event.item_id for event in self.events})


class RecommendationRepository:
    """The only production path from persisted splits to recommender training."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def load_split(
        self,
        dataset_version_id: str,
        split_name: SplitName,
        cutoff: datetime | None = None,
    ) -> PersistedSplitData:
        stmt = (
            select(Interaction, Item, SplitAssignment)
            .join(
                SplitAssignment,
                and_(
                    SplitAssignment.event_id == Interaction.event_id,
                    SplitAssignment.dataset_version_id == Interaction.dataset_version_id,
                ),
            )
            .outerjoin(Item, Item.item_id == Interaction.item_id)
            .where(
                Interaction.dataset_version_id == dataset_version_id,
                SplitAssignment.dataset_version_id == dataset_version_id,
                SplitAssignment.split_name == split_name,
                Interaction.item_id.is_not(None),
            )
            .order_by(Interaction.event_timestamp.asc(), Interaction.event_id.asc())
        )
        if cutoff is not None:
            stmt = stmt.where(Interaction.event_timestamp <= cutoff)
        rows = (await self.session.execute(stmt)).all()
        if not rows:
            raise ValueError(
                "no persisted "
                f"{split_name.value} split assignments for dataset {dataset_version_id}"
            )
        events = [
            TrainingEvent(
                event_id=interaction.event_id,
                user_id=interaction.user_id,
                item_id=interaction.item_id or "",
                event_type=interaction.event_type,
                timestamp=interaction.event_timestamp,
                split_name=assignment.split_name,
                category_id=item.category_id if item else None,
            )
            for interaction, item, assignment in rows
        ]
        active_items = set(
            (await self.session.scalars(select(Item.item_id).where(Item.active.is_(True)))).all()
        )
        config = rows[0][2].split_configuration
        return PersistedSplitData(
            dataset_version_id=dataset_version_id,
            split_name=split_name,
            events=events,
            active_items=active_items,
            minimum_timestamp=events[0].timestamp,
            maximum_timestamp=events[-1].timestamp,
            split_configuration=config,
        )

    async def load_training_data(
        self, dataset_version_id: str, cutoff: datetime | None = None
    ) -> PersistedSplitData:
        """Load train assignments only; callers cannot substitute another label."""
        return await self.load_split(dataset_version_id, SplitName.TRAIN, cutoff)

    async def create_model(self, model: ModelVersion) -> None:
        self.session.add(model)
        await self.session.flush()

    async def commit(self) -> None:
        """Commit a registry lifecycle transition independently of later model work."""
        await self.session.commit()

    async def rollback(self) -> None:
        await self.session.rollback()

    async def get_model(self, model_version_id: str) -> ModelVersion | None:
        return await self.session.get(ModelVersion, model_version_id)

    async def list_models(self) -> list[ModelVersion]:
        return list(
            (
                await self.session.scalars(
                    select(ModelVersion).order_by(ModelVersion.created_at.desc())
                )
            ).all()
        )

    async def mark_model(
        self,
        model: ModelVersion,
        status: TrainingStatus,
        *,
        artifact_path: str | None = None,
        artifact_checksum: str | None = None,
        error_message: str | None = None,
    ) -> None:
        from datetime import UTC
        from datetime import datetime as datetime_type

        model.training_status = status
        if artifact_path is not None:
            model.artifact_path = artifact_path
        if artifact_checksum is not None:
            model.artifact_checksum = artifact_checksum
        model.error_message = error_message
        if status in {TrainingStatus.COMPLETED, TrainingStatus.FAILED}:
            model.training_completed_at = datetime_type.now(UTC)
        await self.session.flush()

    async def add_evaluation_results(self, results: list[EvaluationResult]) -> None:
        from sqlalchemy.dialects.postgresql import insert

        for result in results:
            values = {
                column.name: getattr(result, column.name)
                for column in EvaluationResult.__table__.columns
                if column.name != "evaluated_at"
            }
            await self.session.execute(
                insert(EvaluationResult)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=[EvaluationResult.evaluation_id],
                    set_={
                        "metric_value": result.metric_value,
                        "sample_size": result.sample_size,
                        "evaluation_configuration": result.evaluation_configuration,
                    },
                )
            )
        await self.session.flush()

    async def list_evaluations(self) -> list[EvaluationResult]:
        return list(
            (
                await self.session.scalars(
                    select(EvaluationResult).order_by(EvaluationResult.evaluated_at.desc())
                )
            ).all()
        )

    async def create_retrieval_configuration(self, record: RetrievalConfiguration) -> None:
        self.session.add(record)
        await self.session.flush()

    async def get_retrieval_configuration(
        self, retrieval_configuration_id: str
    ) -> RetrievalConfiguration | None:
        return await self.session.get(RetrievalConfiguration, retrieval_configuration_id)

    async def list_retrieval_configurations(self) -> list[RetrievalConfiguration]:
        return list(
            (
                await self.session.scalars(
                    select(RetrievalConfiguration).order_by(
                        RetrievalConfiguration.created_at.desc()
                    )
                )
            ).all()
        )

    async def create_analysis_run(self, run: AnalysisRun) -> None:
        self.session.add(run)
        await self.session.flush()

    async def get_analysis_run(self, run_id: str) -> AnalysisRun | None:
        return await self.session.get(AnalysisRun, run_id)

    async def list_analysis_runs(self, run_type: str) -> list[AnalysisRun]:
        return list(
            (
                await self.session.scalars(
                    select(AnalysisRun)
                    .where(AnalysisRun.run_type == run_type)
                    .order_by(AnalysisRun.created_at.desc())
                )
            ).all()
        )

    async def create_ranking_dataset(self, record: RankingDatasetVersion) -> None:
        self.session.add(record)
        await self.session.flush()

    async def get_ranking_dataset(self, version: str) -> RankingDatasetVersion | None:
        return await self.session.get(RankingDatasetVersion, version)

    async def list_ranking_datasets(self) -> list[RankingDatasetVersion]:
        return list(
            (
                await self.session.scalars(
                    select(RankingDatasetVersion).order_by(RankingDatasetVersion.created_at.desc())
                )
            ).all()
        )

    async def create_uplift_dataset(self, record: UpliftDatasetVersion) -> None:
        self.session.add(record)
        await self.session.flush()

    async def get_uplift_dataset(self, version: str) -> UpliftDatasetVersion | None:
        return await self.session.get(UpliftDatasetVersion, version)

    async def list_uplift_datasets(self) -> list[UpliftDatasetVersion]:
        return list(
            (
                await self.session.scalars(
                    select(UpliftDatasetVersion).order_by(UpliftDatasetVersion.created_at.desc())
                )
            ).all()
        )

    async def create_targeting_policy(self, record: TargetingPolicyVersion) -> None:
        self.session.add(record)
        await self.session.flush()

    async def get_targeting_policy(self, version: str) -> TargetingPolicyVersion | None:
        return await self.session.get(TargetingPolicyVersion, version)

    async def list_targeting_policies(self) -> list[TargetingPolicyVersion]:
        return list(
            (
                await self.session.scalars(
                    select(TargetingPolicyVersion).order_by(
                        TargetingPolicyVersion.created_at.desc()
                    )
                )
            ).all()
        )
