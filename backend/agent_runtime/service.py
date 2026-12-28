import logging
from time import perf_counter
from uuid import UUID

from llm.clients.embeddings import embed_text
from llm.chat_models import build_chat_model
from llm.repository.repo_factory import get_conversation_model_config_repo
from personalization.profile.models import GeoMetadata
from personalization.profile.service import build_user_profile
from agents.profile_management.profile import build_profile_management_profile
from agent_runtime.models.agent_execution_context import AgentExecutionContext
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.main_state import MainState
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_question import AgentQuestionStatus, AgentQuestionUpdate
from agent_runtime.models.orchestrator_payload import OrchestratorPayload
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.orchestrator import run_agent
from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from conversation.context_builder import build_roundtrip_context
from conversation.conversation import generate_conversation_title
from conversation.models.roundtrips import ConversationRoundtrip
from conversation.models.roundtrips import ConversationRoundtripStatus
from conversation.repository.repo_factory import get_conversation_repo
from conversation.summary_service import update_conversation_summary
from agents.main.request import initialize_request_agent_state
from llm.conversation_model_config import ConversationModelConfig
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, register_default_tools, register_agent_tools

logger = logging.getLogger(__name__)

FAILURE_RESPONSE = "The request could not be completed. Please try again."


def _build_task_with_attachments(user_query: str, roundtrip_metadata: dict | None) -> str:
    attachments = (roundtrip_metadata or {}).get("attachments", [])
    if not isinstance(attachments, list) or not attachments:
        return user_query

    attachment_lines = []
    for attachment in attachments:
        if not isinstance(attachment, dict):
            continue
        filename = attachment.get("filename")
        asset_id = attachment.get("asset_id")
        if not isinstance(filename, str) or not filename.strip():
            continue
        line = f"- {filename.strip()}"
        if isinstance(asset_id, str) and asset_id.strip():
            line += f" (asset_id: {asset_id.strip()})"
        attachment_lines.append(line)
    if not attachment_lines:
        return user_query
    return f"{user_query}\n\nAttached files:\n" + "\n".join(attachment_lines)


def run_request_orchestrator_for_query(
    conversation_id: str,
    user_query: str,
    user_id: str | None = None,
    context_limit: int = 5,
    geometadata: GeoMetadata | None = None,
    roundtrip_id: str | None = None,
    allow_questions: bool = False,
) -> tuple[OrchestratorResult, ConversationRoundtrip]:
    started_at = perf_counter()
    repo = get_conversation_repo()
    model_config_repo = get_conversation_model_config_repo()
    conversation = repo.get_conversation(UUID(conversation_id))
    if conversation is None:
        raise ValueError(f"Conversation not found: {conversation_id}")

    resolved_user_id = user_id.strip() if isinstance(user_id, str) else None
    if not resolved_user_id:
        raise ValueError("user_id is required")

    conversation_user_id = conversation.user_id.strip() if isinstance(conversation.user_id, str) else conversation.user_id
    if resolved_user_id != conversation_user_id:
        raise ValueError(
            f"Conversation {conversation_id} belongs to user {conversation.user_id}, not {resolved_user_id}"
        )

    if roundtrip_id:
        roundtrip = repo.get_roundtrip(UUID(roundtrip_id))
        if roundtrip is None or roundtrip.conversation_id != UUID(conversation_id):
            raise ValueError(f"Roundtrip not found: {roundtrip_id}")
        if not roundtrip.model_provider or not roundtrip.model:
            raise ValueError(f"Roundtrip has no model selection: {roundtrip_id}")
        resolved_model_config = ConversationModelConfig(
            provider=roundtrip.model_provider,
            model=roundtrip.model,
        )
    else:
        resolved_model_config = model_config_repo.resolve(UUID(conversation_id))
        roundtrip = repo.create_pending_roundtrip(
            UUID(conversation_id),
            user_query,
            model_provider=resolved_model_config.provider,
            model=resolved_model_config.model,
        )

    state_repository = AgentStateRepository()
    existing_state = None
    answered_questions = []
    if roundtrip_id:
        main_state_row = state_repository.get_state(roundtrip_id=roundtrip.id)
        main_state_id = main_state_row["id"] if main_state_row else None
        if main_state_id is not None:
            register_default_tools()
            existing_state = state_repository.load_main_state(
                roundtrip.id,
                state_type=AgentState,
                resolve_tool=GLOBAL_TOOL_REGISTRY.get,
                llm=build_chat_model(
                    provider=resolved_model_config.provider,
                    model_name=resolved_model_config.model,
                ),
                register_profiles=register_agent_tools,
            )

    if existing_state is not None:
        main_state = MainState(
            task=existing_state.inputs.request_task or existing_state.inputs.task or user_query,
            execution_context=existing_state.execution_context,
            main_agent_state=existing_state,
            llm=existing_state.llm,
        )
        question_repository = AgentQuestionRepository()
        answered_questions = question_repository.search_questions(
            agent_state_id=existing_state.execution.id,
            status=AgentQuestionStatus.ANSWERED,
        )
    else:
        conversation_context = build_roundtrip_context(
            conversation_id,
            limit=context_limit,
            include_roundtrip_id=roundtrip.id,
        )
        user_profile = build_user_profile(
            user_id=resolved_user_id,
            geometadata=geometadata,
        )
        execution_context = AgentExecutionContext.new(
            conversation_context=conversation_context,
            user_profile=user_profile,
            conversation_id=conversation_id,
            roundtrip_id=roundtrip.id,
            model_config=resolved_model_config,
            allow_questions=allow_questions,
        )
        main_state = MainState.new(
            task=_build_task_with_attachments(user_query, roundtrip.metadata),
            execution_context=execution_context,
            agent_profiles=[
                build_profile_management_profile(user_profile),
            ],
        )

        execution_state = initialize_request_agent_state(main_state)
        from conversation.repository.repo_factory import get_message_repo
        execution_state.execution.message_cursor = get_message_repo().get_triggering_message_index(roundtrip.id)
        execution_state.save_state()
    try:
        orchestrator_result = run_agent(main_state)
    except Exception as exc:
        logger.exception("Agent workflow failed", extra={"conversation_id": conversation_id, "roundtrip_id": str(roundtrip.id)})
        repo.update_roundtrip(
            roundtrip.id,
            FAILURE_RESPONSE,
            OrchestratorPayload(),
            metadata={"error": True, "error_detail": str(exc)[:2_000]},
            status=ConversationRoundtripStatus.FAILED,
            assistant_metadata={"error": True},
        )
        raise
    execution_progress = AgentStateRepository().get_state(roundtrip_id=roundtrip.id) or {}
    waiting_for_input = execution_progress.get("status") == AgentLifecycleStatus.WAITING_FOR_INPUT.value

    # A lifecycle failure can occur after the reasoner has already produced a
    # usable response (for example, during a later bookkeeping step). Never
    # replace that response with the generic failure message; only classify the
    # roundtrip as failed when no user-visible response was produced.
    if not waiting_for_input and not orchestrator_result.raw_response.strip():
        roundtrip = repo.update_roundtrip(
            roundtrip.id,
            FAILURE_RESPONSE,
            OrchestratorPayload(),
            metadata={"error": True},
            status=ConversationRoundtripStatus.FAILED,
            assistant_metadata={"error": True},
        )
        return orchestrator_result, roundtrip

    roundtrip_latency_ms = int((perf_counter() - started_at) * 1000)
    orchestrator_result = orchestrator_result.with_roundtrip_latency(roundtrip_latency_ms)
    payload, _ = orchestrator_result.to_persistence_models()
    roundtrip_summary = orchestrator_result.roundtrip_summary

    roundtrip_summary_embedding = embed_text(roundtrip_summary) if roundtrip_summary else None
    roundtrip = repo.update_roundtrip(
        roundtrip.id,
        orchestrator_result.raw_response,
        payload,
        roundtrip_summary=roundtrip_summary,
        roundtrip_summary_embedding=roundtrip_summary_embedding,
        status=(ConversationRoundtripStatus.WAITING_FOR_INPUT if waiting_for_input else ConversationRoundtripStatus.COMPLETED),
    )
    if (
        existing_state is not None
        and answered_questions
        and not waiting_for_input
        and main_state.main_agent_state.execution.status != AgentLifecycleStatus.FAILED
    ):
        AgentQuestionRepository().update_questions([
            AgentQuestionUpdate(
                question_id=item.id,
                status=AgentQuestionStatus.PROCESSED,
            )
            for item in answered_questions
        ])
    try:
        update_conversation_summary(
            conversation_id,
            model=roundtrip.model,
            provider=roundtrip.model_provider,
            roundtrip_id=str(roundtrip.id),
            user_id=resolved_user_id,
        )
    except Exception:
        logger.exception("Failed to update conversation summary", extra={"conversation_id": conversation_id})
    # Temporary: restore first-prompt conversation titles during the migration.
    conversation = repo.get_conversation(UUID(conversation_id))
    current_title = (conversation.title or "").strip().casefold() if conversation else ""
    if not current_title:
        fallback_title = " ".join(user_query.split()).strip()[:60] or "Untitled"
        try:
            title = generate_conversation_title(user_query) or fallback_title
        except Exception:
            title = fallback_title
        repo.update_conversation(UUID(conversation_id), title=title)
    return orchestrator_result, roundtrip
