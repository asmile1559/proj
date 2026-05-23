from __future__ import annotations

from collections import Counter, defaultdict

from proj.dataset.schema import PairCategory, PairRecord, SeedExample


class DatasetValidationError(ValueError):
    """Raised when seeds or pairs violate Stage-1 invariants."""


ALLOWED_VARIANT_ROLES = {"canonical", "paraphrase", "negative", "contrastive"}


def validate_seeds(seeds: list[SeedExample]) -> None:
    if not seeds:
        raise DatasetValidationError("Seed list is empty")

    seed_ids = [seed.seed_id for seed in seeds]
    duplicate_ids = [seed_id for seed_id, count in Counter(seed_ids).items() if count > 1]
    if duplicate_ids:
        raise DatasetValidationError(
            f"Duplicate seed ids found: {', '.join(sorted(duplicate_ids))}"
        )

    intent_groups: dict[tuple[str, str], list[SeedExample]] = defaultdict(list)
    for seed in seeds:
        if not seed.text.strip():
            raise DatasetValidationError(f"Seed {seed.seed_id} has empty text")
        if seed.variant_role not in ALLOWED_VARIANT_ROLES:
            raise DatasetValidationError(
                f"Seed {seed.seed_id} has unsupported variant_role: {seed.variant_role}"
            )
        intent_groups[(seed.task_type, seed.intent_id)].append(seed)

    for group_key, items in intent_groups.items():
        canonical_count = sum(1 for item in items if item.variant_role == "canonical")
        if canonical_count == 0:
            raise DatasetValidationError(
                "Each intent group needs at least one canonical seed: "
                f"task_type={group_key[0]}, intent_id={group_key[1]}"
            )

    task_type_counts = Counter(seed.task_type for seed in seeds)
    if any(count < 2 for count in task_type_counts.values()):
        raise DatasetValidationError(
            "Each task_type needs at least two seeds so semantic-far pairing remains meaningful"
        )


def validate_pairs(pairs: list[PairRecord]) -> None:
    if not pairs:
        raise DatasetValidationError("Pair list is empty")

    pair_ids = [pair.pair_id for pair in pairs]
    duplicates = [pair_id for pair_id, count in Counter(pair_ids).items() if count > 1]
    if duplicates:
        raise DatasetValidationError(
            f"Duplicate pair ids found: {', '.join(sorted(duplicates))}"
        )

    for pair in pairs:
        if not pair.q_text.strip() or not pair.c_text.strip():
            raise DatasetValidationError(f"Pair {pair.pair_id} contains empty text")
        if pair.task_type != pair.q_task_type:
            raise DatasetValidationError(
                f"Pair {pair.pair_id} must keep task_type aligned with q_task_type"
            )
        if not pair.q_variant_role or not pair.c_variant_role:
            raise DatasetValidationError(
                f"Pair {pair.pair_id} must include q/c variant roles"
            )

        if pair.category is PairCategory.EXACT_MATCH:
            if pair.q_seed_id != pair.c_seed_id:
                raise DatasetValidationError(
                    f"Exact pair {pair.pair_id} must use the same q/c seed id"
                )
            if pair.q_text != pair.c_text:
                raise DatasetValidationError(
                    f"Exact pair {pair.pair_id} must have identical q/c text"
                )
            if pair.shared_intent_id != pair.q_intent_id:
                raise DatasetValidationError(
                    f"Exact pair {pair.pair_id} should expose its shared intent"
                )
            if pair.candidate_distance_label != "identical_seed":
                raise DatasetValidationError(
                    f"Exact pair {pair.pair_id} must use identical_seed distance label"
                )

        if pair.category is PairCategory.SEMANTIC_NEAR:
            if pair.q_seed_id == pair.c_seed_id:
                raise DatasetValidationError(
                    f"Semantic-near pair {pair.pair_id} must use different seed ids"
                )
            if pair.q_intent_id != pair.c_intent_id:
                raise DatasetValidationError(
                    f"Semantic-near pair {pair.pair_id} must share the same intent"
                )
            if pair.shared_intent_id != pair.q_intent_id:
                raise DatasetValidationError(
                    f"Semantic-near pair {pair.pair_id} should expose its shared intent"
                )
            if pair.q_task_type != pair.c_task_type:
                raise DatasetValidationError(
                    f"Semantic-near pair {pair.pair_id} must stay within the same task_type"
                )
            if pair.candidate_distance_label != "same_intent_different_surface_form":
                raise DatasetValidationError(
                    f"Semantic-near pair {pair.pair_id} must use same-intent distance label"
                )

        if pair.category is PairCategory.SEMANTIC_FAR:
            if pair.q_intent_id == pair.c_intent_id:
                raise DatasetValidationError(
                    f"Semantic-far pair {pair.pair_id} must have different intents"
                )
            if pair.shared_intent_id is not None:
                raise DatasetValidationError(
                    f"Semantic-far pair {pair.pair_id} cannot expose a shared intent"
                )
            if pair.candidate_distance_label not in {
                "different_intent_same_task_type",
                "different_intent_different_task_type",
            }:
                raise DatasetValidationError(
                    f"Semantic-far pair {pair.pair_id} has invalid distance label"
                )
